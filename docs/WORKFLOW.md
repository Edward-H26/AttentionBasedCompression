# Workflow

The method (ProphetKV-inspired query-attention prompt compression), stage by stage. For installation see [SETUP.md](SETUP.md); for measured numbers and caveats see [RESULTS.md](RESULTS.md).

## 0. Motivation

RAG generation prompts grow with the number of retrieved chunks. Each additional chunk adds tokens to the prompt, increasing latency and cost, and *most of those tokens carry no useful signal for answering the question*. Token-level compression — keeping only the document tokens the model actually attends to — can drop prompt size sharply with little or no loss in answer quality.

The challenge is *which* tokens to keep. The intuition adopted here is: **the tokens that the literal user-question tokens attend to most strongly are the tokens that matter for answering**. This is the same query-driven prioritization signal that ProphetKV (arXiv 2602.02579) uses to decide what to recompute in a KV cache; this project applies the signal to *prompt-token deletion before generation*.

### Methods evaluated

| Method | Signal | Per-chunk allocation | Model dependency | Reference |
|--------|--------|----------------------|------------------|-----------|
| **`attention_token_compression`** (ours) | Generator's own attention from question→doc tokens | Yes — sqrt-length-normalized chunk score | Same model for scoring + generation (V1 spec self-attention mode) or transferred attention from a small scorer (hybrid mode) | ProphetKV-inspired; arXiv:2602.02579 |
| `first_n_top_K` | None — length only | No | None | Length-only control baseline |
| `raw_top_K` | None — no compression | No | None | Upper-bound control |
| **`llmlingua2`** | Trained binary classifier (`microsoft/llmlingua-2-xlm-roberta-large-meetingbank`) | No — global, on the joined prompt | Independent encoder model (~500 MB), separate from the generator | Pan et al. 2024, [microsoft/LLMLingua](https://github.com/microsoft/LLMLingua) |

LLMLingua-2 is included as a *paradigm comparison*: it uses a fine-tuned classifier to label each token keep/drop (no live attention, no generator interaction during compression). When the attention method beats LLMLingua-2 on QA tasks, that is evidence the generator's *own* attention pattern is a stronger compression signal than a generic trained classifier; when LLMLingua-2 beats us, that signals our attention signal is too noisy or too generator-specific.

### What this is *not*

- **Not ProphetKV.** ProphetKV recomputes selected KV-cache entries; this project deletes prompt tokens before generation.
- **Not retrieval-aware.** This project does not modify retrieval or reranking; it operates on the post-retrieval, post-rerank top-K.

## 1. Pipeline at a glance

```
your retrieval+rerank pipeline       (from Rankify)
                |
                v
      JSONL: { question, contexts:[...], answers, metadata }
                |
                v
+----------------------------------------------------------------+
|  compression/ pipeline (this repo)                             |
|                                                                |
|  benchmark_adapter   →  RAGExample objects                     |
|  prompt_segments     →  typed segment list with role tags      |
|  token_mapping       →  TokenizedPrompt (tokens, roles, sinks) |
|  attention_scorer    →  doc-token scores via streaming hooks   |
|  word_units          →  group BPE tokens into word units       |
|  budget_allocator    →  per-chunk quota under budget B         |
|  reconstruction      →  compressed context text                |
|  baselines           →  first-N control + LLMLingua-2          |
|  generation          →  answer (local) OR                      |
|  inference_api       →  answer (HF Inference API)              |
|       both conform to Protocol `compression.Generator`         |
|  evaluation          →  EM, F1                                 |
|  visualization       →  heatmaps, kept/dropped overlays        |
|  logging_utils       →  results.jsonl, sidecar, failures       |
+----------------------------------------------------------------+
                |
                v
   outputs/<run>/<model>/<dataset>/results.jsonl + sidecar + viz
```

The pipeline does **not** perform retrieval or reranking. It consumes whatever your upstream retriever delivered as `contexts` in the input JSONL.

## 2. Stage-by-stage detail

### 2.1 Adapt input → `RAGExample`

[`compression/benchmark_adapter.py`](../compression/benchmark_adapter.py) reads JSONL rows and produces:

```python
RAGExample(
    example_id="nq_3517",
    question="Where was the first Coca-Cola sold?",
    contexts=[Context(context_id=..., title=..., text=..., rank=1), ...],
    answers=["Atlanta", "Atlanta, Georgia"],
)
```

Only the top `raw_top_k` contexts (default 5; V1 spec calls for 10) are passed downstream. The adapter is permissive about field names (`question`/`query`, `contexts`/`documents`/`passages`/`ctxs`, etc.) so it works against multiple benchmark schemas without code changes.

### 2.2 Build the *scoring* prompt

The scoring prompt has `Contexts → Question` order, **opposite** to the generation prompt. This is mandatory: a decoder-only causal LM masks attention to future positions, so query tokens cannot attend to context tokens unless the context tokens come first.

[`compression/prompt_segments.py:build_scoring_segments`](../compression/prompt_segments.py) emits a typed segment list:

```
instruction        — system instruction, scored as background
context_label      — literal "Contexts:" line
metadata × N       — per-chunk header "[DOC 3 | id=... | title=...]"
document × N       — chunk body text (the only role candidates for deletion)
separator × N      — "\n\n" between chunks
question_label     — literal "Question:"
query              — the question text itself (the only role used as query rows)
answer_label       — literal "Answer:"
```

The instruction text in V1 demands a 1-5 word span answer:
```
You are a question-answering assistant. Read the contexts and answer the question
with the SHORTEST POSSIBLE answer span — typically 1-5 words copied directly
from the context. Do not write a full sentence ...
```

This wording is critical for EM/F1 — earlier verbose-answer instructions caused models to emit "Yes, Lincoln was the sixteenth President" when the gold was just `"yes"`, dropping F1 from 100 % to 18 %.

### 2.3 Tokenize with span tracking

[`compression/token_mapping.py:tokenize_segments`](../compression/token_mapping.py) tokenizes each segment with `add_special_tokens=False`, concatenates the IDs, then optionally wraps with the model's chat template. Wrapper tokens are tagged `role="special"`.

Output: a `TokenizedPrompt` with one `TokenRecord` per final token, plus three index lists:
- `query_positions` — positions whose `role == "query"`
- `document_positions` — positions whose `role == "document"`, *minus* sink-excluded positions
- `sink_excluded_positions` — BOS, first 4 doc tokens of each chunk, doc token immediately after metadata

The pipeline asserts `min(query_positions) > max(document_positions)` so the causal mask doesn't make the scoring step a no-op.

### 2.4 Run the scoring forward pass

[`compression/attention_scorer.py:AttentionScorer.score`](../compression/attention_scorer.py) calls the model with `output_attentions=True, attn_implementation="eager"`. For each layer it:

1. Indexes `attentions[L][0, :, query_positions, :][:, :, document_positions]` → `[heads, |Q|, |D|]`
2. Reduces heads → `[|Q|, |D|]` (mode configurable: `mean` (default), `max`, or `top_k_mean` with `head_top_k`)
3. Reduces query → `[|D|]` (mode configurable)
4. Optionally moves to CPU and accumulates

After the loop, the per-layer `[|D|]` vectors are stacked, optionally subsetted (see §6 R2), and reduced to a single `[|D|]` doc-score vector via mean over usable layers.

Layers whose attention output is `None` (e.g., Qwen3.5's DeltaNet layers) or non-conforming shape are skipped and logged. The run aborts hard if `usable_layers / total_layers < 0.50`.

### 2.5 Group BPE tokens into word units

[`compression/word_units.py:group_word_units`](../compression/word_units.py) walks the doc tokens in order and starts a new word unit whenever a token begins with a leading-space marker (`Ġ` for GPT-2 BPE, `▁` for SentencePiece, or a literal space). Each word unit's score is the **max** over its constituent subword scores (V1 default). This avoids subword-fragment artifacts ("Eiffel" minus the middle subword detokenizes to "Eel").

### 2.6 Allocate budget across chunks

[`compression/budget_allocator.py:allocate_and_select`](../compression/budget_allocator.py):

1. Per-chunk score: `chunk_score = mean(top_K_unit_scores) / sqrt(num_doc_tokens_in_chunk)` where K = `chunk_top_k_fraction × num_word_units` (default 10 %, clamped to [1, 32]).
2. Initial quota per chunk: `B × chunk_score / sum(chunk_scores)` floored, capped at `chunk_max_fraction_of_budget × B` (default 40 %).
3. Greedy fill: distribute remaining budget by largest fractional remainder, then by chunk score, then by retrieval rank.
4. A chunk with `quota == 0` is dropped entirely.

### 2.7 Within-chunk word-unit selection

For each retained chunk, sort word units by score (max-aggregated), greedily pick whole units until the chunk's quota is reached. Word atomicity is mandatory — the budget allocator may underfill by up to `(largest-unselected-unit-token-count − 1)`; the slack is logged.

### 2.8 Reconstruct compressed context

[`compression/reconstruction.py`](../compression/reconstruction.py) detokenizes the kept token IDs in original document order, preserves the chunk's metadata header (e.g., `[DOC 2 | id=abc | title=...]`), and drops empty chunks. No ellipses, no `[removed]` sentinels — the compressed prompt looks like a smaller version of the original.

### 2.9 Build the *generation* prompt

[`compression/prompt_segments.py:build_generation_prompt`](../compression/prompt_segments.py) uses the `rankify_compat` template — `Question → Contexts` order, with the literal typo from rankify preserved verbatim:

```
You are a question-answering assistant. Read the contexts and answer the question
with the SHORTEST POSSIBLE answer span — typically 1-5 words copied directly
from the context. Do not write a full sentence, do not restate the question, ...
Question: {question}
Contexts:
{compressed_context}
Answer:
```

The scoring prompt and generation prompt are intentionally different — they serve different jobs.

### 2.10 Generate the answer

Two backends, selected by `generation.backend` in YAML:

- **`local`** ([`compression/generation.py`](../compression/generation.py)) — uses the loaded HF model. Required for V1-style same-model scoring + generation. Needs ≥24 GB free VRAM for an 8B generator.
- **`hf_inference_api`** ([`compression/inference_api.py`](../compression/inference_api.py)) — POSTs to `huggingface_hub.InferenceClient.chat.completions.create`. The scoring step still runs locally (the API does not expose attention weights). For Qwen3+ models the call sets `extra_body={"chat_template_kwargs": {"enable_thinking": False}}` to disable thinking-mode budget burn.

Generation uses deterministic settings: `do_sample=False`, `num_beams=1`, `max_new_tokens=48`. For Qwen the post-processing strips any residual `<think>...</think>` block.

### 2.11 Evaluate

[`compression/evaluation.py:best_em_f1`](../compression/evaluation.py) is SQuAD-style: lowercase, strip articles, strip punctuation, normalize whitespace, take the best EM and best F1 over all gold answers.

### 2.12 Log + visualize

[`compression/logging_utils.py`](../compression/logging_utils.py) emits the native results row, the per-token sidecar, the deletion audit CSV, and the failure log. [`compression/visualization.py`](../compression/visualization.py) writes the per-example artifacts:

- `attention_heatmap.png` — per-layer doc scores
- `token_overlay.md` — markdown text, dropped words wrapped in `~~strikethrough~~`
- `token_overlay.png` — matplotlib figure, kept words colored by score
- `chunk_allocation.png` — stacked bar of per-chunk quotas across budgets
- `compressed_prompt.txt`, `raw_prompt.txt`

No HTML is emitted by the pipeline.

## 3. The two prompts side by side

Causal validity requires the scoring and generation prompts have different orders:

```
SCORING PROMPT  (used to compute attention scores):
    instruction
    Contexts:
        [DOC 1 | ...] body...
        [DOC 2 | ...] body...
        ...
    Question: {question}                  ← query tokens come AFTER docs
    Answer:                                  so they CAN attend to docs

GENERATION PROMPT  (used to actually generate the answer):
    instruction
    Question: {question}                  ← question first (rankify_compat)
    Contexts:
        [DOC 1 | ...] body...
        ...
    Answer:
```

## 4. Failure handling

A `FailureTracker` ([compression/failure_policy.py](../compression/failure_policy.py)) maintains per-(model, dataset) counters:

- Per-example failures are caught (NaN scores, OOM, malformed shapes, network errors), logged to `failures.jsonl`, and the example is excluded from EM/F1.
- If failure rate exceeds `failure_policy.abort_threshold_fraction` after `attempted_floor_for_threshold` examples have been attempted, the run aborts with a diagnostic.

In hybrid mode, generation-stage failures (HF Inference API timeouts, 5xx, rate limits) also feed the tracker.

## 5. Determinism

Set automatically when `determinism.cudnn_deterministic: true`:

- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`
- `torch.use_deterministic_algorithms(True, warn_only=True)`
- `os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"`

Plus `do_sample=False` for generation. Two runs on the same GPU + same `transformers` version produce identical EM/F1 in local mode. **HF Inference API generation is not deterministic** — different provider replicas, different batching, different quantization.

## 6. R2 refinement: `layer_subset = late_half`

### 6.0 R2 derivation in formulas

Let the scoring prompt have `L` usable layers (after skipping non-standard layers in hybrid architectures), `H` heads per layer, `|Q|` query positions, and `|D|` scoreable document positions. After the forward pass, each usable layer `l ∈ {1, ..., L}` produces a sliced attention block:

$$
A^{(l)} \in \mathbb{R}^{H \times |Q| \times |D|},\quad
A^{(l)}_{h,q,d} \;=\; \mathrm{softmax}_d\!\bigl(\mathrm{logits}^{(l)}_{h,q,d}\bigr) \;\in\; [0,1]
$$

Step 1 — head aggregation (mean over H heads):

$$
H^{(l)}_{q,d} \;=\; \frac{1}{H}\sum_{h=1}^{H} A^{(l)}_{h,q,d}
$$

Step 2 — query aggregation (sum over the literal question tokens):

$$
q^{(l)}_d \;=\; \sum_{q=1}^{|Q|} H^{(l)}_{q,d}
\;=\; \sum_{q=1}^{|Q|} \frac{1}{H}\sum_{h=1}^{H} A^{(l)}_{h,q,d}
$$

Step 3 — layer fusion. **This is the single point where R1 and R2 differ.**

R1 (`layer_subset = all`) — average over all usable layers:

$$
s^{\,R1}_d \;=\; \frac{1}{L}\sum_{l=1}^{L} q^{(l)}_d
$$

R2 (`layer_subset = late_half`) — average over only the late half of usable layers:

$$
s^{\,R2}_d \;=\; \frac{1}{\lceil L/2 \rceil}\sum_{l=\lfloor L/2\rfloor + 1}^{L} q^{(l)}_d
$$

Equivalently, with `L_late = L − ⌊L/2⌋`:

$$
s^{\,R2}_d \;=\; \frac{1}{L_{\text{late}}}\sum_{l=\lfloor L/2\rfloor + 1}^{L} q^{(l)}_d
$$

For Llama-3.1-8B (L = 32 usable layers), R1 averages over layers 1–32; R2 averages over layers 17–32. For Qwen3.5-9B (L = 36) the cut is at layer 19. For gemma-4-E4B-it (L = 30) the cut is at layer 16.

Step 4 — word-unit aggregation (max over the subwords of unit `u`):

$$
\hat{s}_u \;=\; \max_{d \,\in\, \text{tokens}(u)} \; s_d \qquad (\text{same formula for R1 and R2})
$$

Step 5 — chunk-level scoring with sqrt-length normalization. Let `T_c` be the number of scoreable doc tokens in chunk `c`, `U_c` the number of word units, `k_c = \mathrm{clamp}(\lceil 0.10 \cdot U_c\rceil,\,1,\,32)`:

$$
\text{chunk\_score}_c \;=\; \frac{\mathrm{mean}\bigl(\mathrm{top}_{k_c}(\hat{s}_u : u \in c)\bigr)}{\sqrt{T_c}}
$$

This produces the per-chunk score consumed by the budget allocator. Steps 4 and 5 are method-shared — the only mathematical difference between R1 and R2 lives in step 3.

### 6.1 Why late layers — the intuition behind the formula

In a decoder-only transformer, **early layers do local lexical / positional bookkeeping; late layers integrate semantics**. Retrieval-head research (Wu et al. 2024) measured exactly which heads in which layers carry the *needle-in-the-haystack* retrieval signal — and found these heads concentrate in the upper third to half of the model. Averaging over all layers (the R1 default) dilutes this signal with noisier early-layer attention that mostly tracks token-level proximity rather than semantic relevance.

The R2 hypothesis: **the second half of usable layers carries the signal that should drive compression decisions; the first half is decoration**.

```python
# compression/attention_scorer.py — late-layer subset
if layer_subset == "late_half" and n_layers >= 2:
    half = n_layers // 2
    subset_stack = per_layer_stack[half:]
```

This is a one-line filter applied *after* the per-layer scores have already been reduced to `[|D|]` shape. The streaming hooks still fire on every layer (we can't skip a forward pass), but the early layers contribute no signal to the final per-doc-token score.

### 6.2 Why this is conservative

R2 is **selective**, not transformative: it changes only the layer-fusion step. Everything else — sink exclusion, head aggregation (`mean`), query aggregation (`sum`), chunk normalization (`sqrt_length`), word-atomic deletion, the budget allocator, the 40 %-per-chunk cap — is identical to R1. A side-by-side R1 vs R2 comparison therefore isolates the late-layer effect cleanly. No confounds.

### 6.3 When R2 helps and when it hurts

- **Helps**: prompts long enough that early-layer noise is non-trivial (top_k ≥ 5; long HotpotQA passages). Generators with deep stacks (≥ 24 layers) where the late-half is still a substantial sample.
- **Hurts (or is no-op)**: short prompts where the answer span is co-located with the chunk header. Generators with a *flat* attention profile across layers (no retrieval-head specialization). Hybrid-architecture models like Qwen3.5 where some layers are non-standard and the "usable" set is pre-filtered.

R2's robustness across (model, dataset) is therefore an empirical question per generator — which is exactly what the R1 vs R2 tables in [RESULTS.md](RESULTS.md) answer.

### 6.4 What was explored and discarded

Three other tweaks were evaluated in earlier sweeps and dropped because they regressed under `top_k=5` even when they helped at `top_k=3`:

- `scoring.head_aggregation = top_k_mean` with `scoring.head_top_k = 3`. Hypothesis: a few "retrieval heads" carry the signal; mean-over-all-heads dilutes. Failed at top_k=5 — at longer prompts, retrieval-relevant heads scatter across more layers and indices; top-3 is too narrow a budget.
- `compression.chunk_top_k_fraction = 0.25`. Hypothesis: 10 % is too narrow a top-K for the chunk-relevance score. Failed at top_k=5 — with 5× more candidate tokens per chunk, broadening from 10 % → 25 % admits more distractor tokens into the chunk score.
- All three (R2 + head + chunk) combined. The broader chunk-top-K dilution dominates the late-layer gain — combinations of individually-positive tweaks can cancel.

The corresponding scoring knobs (`scoring.head_aggregation`, `scoring.head_top_k`, `compression.chunk_top_k_fraction`) remain in the config so callers can re-experiment, but they are off by default.

Implemented as a config knob — opt in via `scoring.layer_subset: late_half` in YAML.

For per-cell R1 vs R2 numbers (n=20 per dataset, 3 generators, 4 budgets, 4 methods), see [RESULTS.md](RESULTS.md).

## 7. The recommended config

After R1 baseline + R2 refinement at top_k=5:

```yaml
scoring:
  layer_subset: late_half        # R2 — robust + best single-cell wins
  head_aggregation: mean         # V1 default
  query_aggregation: sum         # V1 default
  min_usable_layer_fraction: 0.50
  sink_exclusion:
    exclude_bos: true
    exclude_first_n_per_chunk: 4
    exclude_metadata_adjacent: true

compression:
  chunk_top_k_fraction: 0.10     # V1 default
  chunk_max_fraction_of_budget: 0.40
  word_atomic: true
  word_unit_score_aggregation: max

generation:
  prompt_template: rankify_compat
  do_sample: false
  max_new_tokens: 48
  strip_qwen_think_tags: true
```

## 8. Design rationale (the WHY behind each stage)

### 8.1 Sink exclusion

In decoder-only LMs, the BOS token and the first few tokens of any sequence absorb disproportionate attention regardless of relevance — the *attention sink* phenomenon (Xiao et al. 2024). Without correction, mean-over-heads + sum-over-query systematically rewards chunk 1 and the first 4 tokens of every chunk, regardless of content.

V1 excludes BOS, the first 4 doc tokens of each chunk, and the doc token immediately following each metadata header line from `document_positions`. Excluded tokens are still emitted in `input_ids` (the model still attends to them); they just do not compete for the budget.

### 8.2 Word-atomic deletion

BPE tokenizers split words across multiple subwords (e.g., `Eiffel` → `["E", "iff", "el"]`). Strict per-token deletion can produce broken or even semantically inverted text (`"Eiffel"` minus the middle subword detokenizes to `"Eel"`). This wrecks readability and makes the deletion log indefensible.

V1 groups subwords by whitespace boundary into **word units** and aggregates per-unit score by **max** over subwords. The budget allocator selects whole units; the compressed text is grammatical at the word level even when token budgets are tight.

### 8.3 Chat-template scoring

Llama-3.1-8B-Instruct and Qwen3.5-9B were post-trained with their official chat templates. Running them on raw concatenated prompts puts them out of distribution; OOD attention patterns are noisy importance signals. V1 wraps the scoring prompt in the model's official chat template directly inside [compression/token_mapping.py](../compression/token_mapping.py) and tags wrapper tokens with role `special` (excluded from both query and document positions). The transformers 5.x `BatchEncoding` return-type difference is normalized inline at every chat-template call site.

### 8.4 Cross-chunk length normalization

Without normalization, longer chunks accumulate more attention mass simply because they have more tokens. V1 normalizes per-chunk scores by `sqrt(num_doc_tokens)`, removing raw-length bias while still rewarding concentrated relevance. Alternatives in the config: `none`, `linear_length`, `zscore`.

### 8.5 Per-layer hook with GPU buffer

V1 extracts attention submatrices via per-layer extraction (no Python `forward_hook` registration — direct iteration over the `outputs.attentions` tuple in [attention_scorer.py](../compression/attention_scorer.py)). Each layer's `[1, H, S, S]` tensor is reduced to `[H, |Q|, |D|]` immediately and freed before the next iteration runs. On an H200 with 141 GB VRAM, the offload target is **GPU**, not CPU, because system RAM is the smaller resource (32 GB).

### 8.6 First-N baseline (in [baselines.py](../compression/baselines.py))

The reporting includes a First-N baseline: take the first B *scoreable* document-body tokens, segment-aware (skip metadata, instruction, labels), backing off to a word-unit boundary on truncation. Without this baseline, "B=256 retains EM" cannot be distinguished from "any compression at this budget retains EM"; with it, the attention claim is falsifiable.

### 8.7 Latency protocol

Latency numbers are noisy without a careful protocol. V1 uses median of 3 timed runs after 5 warmup runs, with `torch.cuda.synchronize()` before/after each timed segment, single-stream, single example at a time, on the same GPU. Configured via the `latency:` block in YAML.

### 8.8 Cross-model scoring (hybrid mode)

When `scoring_model_id` is set, the attention signal driving compression comes from a *different* model than the one that finally generates the answer. This is a methodological deviation from V1 and changes how the numbers should be read:

- The attention pattern of a 0.5B scoring model is correlated with, but not identical to, that of an 8B generator. Compression decisions become a *transferred-attention* signal, not a self-attention signal.
- Empirically this still works for span-extraction QA (NQ, TriviaQA, HotpotQA) because question-to-context attention concentrates on similar spans across model sizes — but this is an **assumption** under hybrid mode, not a guarantee.
- For publication-grade numbers, prefer local-only mode (same model for scoring and generation). Hybrid mode is a tool for development on low-VRAM environments and for isolating the attention-signal effect from the generation-model effect.

## 9. Knobs you can change

All in `configs/attention_compression.yaml` (or `configs/v50_hybrid.yaml` for hybrid mode):

- `raw_top_k` — number of retrieved chunks compressed (default 5; V1 spec calls for 10).
- `budgets` — list of B values to evaluate (default `[128, 256, 384, 512]`; V1 spec lists `[128, 256, 384, 512, 768, 1024]`).
- `scoring.layer_subset` — `all` (default), `late_half`, or `early_half`. **R2 recommended `late_half`** — see [RESULTS.md](RESULTS.md).
- `scoring.head_aggregation` — `mean` (default), `max`, or `top_k_mean`.
- `scoring.head_top_k` — used only when `head_aggregation = top_k_mean`.
- `scoring.query_aggregation` — `sum` (default), `mean`, or `max`.
- `scoring.min_usable_layer_fraction` — failure threshold (default 0.50).
- `scoring.sink_exclusion.exclude_first_n_per_chunk` — first-N sink (default 4).
- `compression.chunk_max_fraction_of_budget` — per-chunk cap (default 0.40).
- `compression.chunk_top_k_fraction` — fraction of scoreable tokens per chunk that contribute to chunk_score (default 0.10).
- `compression.cross_chunk_normalization` — `sqrt_length` (default), `none`, `linear_length`, `zscore`.
- `compression.word_unit_score_aggregation` — `max` (default), `sum`, `mean`.
- `generation.backend` — `local` (default) or `hf_inference_api`. The latter calls each model in `models:` over HTTP via `huggingface_hub.InferenceClient`. Attention scoring still runs locally because the API does not expose attention weights.
- `scoring_model_id` — when set, this small local model is used for the attention-scoring forward pass instead of each model in `models:`. Required when `generation.backend == hf_inference_api`. See §8.8.

## 10. References

- ProphetKV: User-Query-Driven Selective Recomputation for Efficient KV Cache Reuse in Retrieval-Augmented Generation. [arXiv:2602.02579](https://arxiv.org/abs/2602.02579).
- Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388).
- StreamingLLM (attention sink phenomenon). Xiao et al. 2024.
- Retrieval Heads (specific heads carry the retrieval signal). Wu et al. 2024.
