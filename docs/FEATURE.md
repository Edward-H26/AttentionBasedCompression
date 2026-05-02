# Feature: ProphetKV-Inspired Attention Token Compression

## Motivation

RAG generation prompts grow with the number of retrieved chunks. Each additional chunk adds tokens to the prompt, increasing latency and cost, and *most of those tokens carry no useful signal for answering the question*. Token-level compression — keeping only the document tokens the model actually attends to — can drop prompt size sharply with little or no loss in answer quality.

The challenge is *which* tokens to keep. The intuition adopted here is: **the tokens that the literal user-question tokens attend to most strongly are the tokens that matter for answering**. This is the same query-driven prioritization signal that ProphetKV uses to decide what to recompute in a KV cache; this project applies the signal to *prompt-token deletion before generation*.

## Method at a glance

For each example:

1. Build a scoring prompt with `Contexts → Question` (causally valid for query-to-document attention in a decoder-only LM). Wrap in the model's chat template.
2. Forward pass with `output_attentions=True`, eager backend.
3. Per layer, extract the `[heads, |question|, |scoreable_doc|]` attention submatrix. Reduce: mean over heads → sum over question tokens. Skip non-standard layers (Qwen3.5 DeltaNet).
4. Average across all usable layers (≥ 50% required).
5. Group BPE subwords into word units; per-unit score = max over subword scores.
6. Compute per-chunk score = `mean(top_k_unit_scores) / sqrt(num_doc_tokens)`. Allocate budget B across chunks proportionally, with a 40%-of-B per-chunk cap and no minimum.
7. Within each chunk, greedily select highest-scoring word units until quota is reached (word-atomic, no partial-word deletion).
8. Reconstruct the compressed context (preserve metadata header, drop empty chunks).
9. Inject into the `rankify_compat` generation prompt; generate; evaluate EM/F1.

## Key design decisions

### Sink exclusion

In decoder-only LMs, the BOS token and the first few tokens of any sequence absorb disproportionate attention regardless of relevance — the well-known *attention sink* phenomenon. Without correction, mean-over-heads + sum-over-query systematically rewards chunk-1 and the first 4 tokens of every chunk, regardless of content.

V1 excludes BOS, the first 4 doc tokens of each chunk, and the doc token immediately following each metadata header line from `document_positions`. Excluded tokens are still emitted in `input_ids` (the model still attends to them); they just do not compete for the budget.

### Word-atomic deletion

BPE tokenizers split words across multiple subwords (e.g., `Eiffel` → `["E", "iff", "el"]`). Strict per-token deletion can produce broken or even semantically inverted text (`"Eiffel"` minus the middle subword detokenizes to `"Eel"`). This wrecks readability and makes the deletion log indefensible.

V1 groups subwords by whitespace boundary into **word units** and aggregates per-unit score by **max** over subwords. The budget allocator selects whole units. The compressed text is grammatical at the word level even when token budgets are tight.

### Chat-template scoring

Llama-3.1-8B-Instruct and Qwen3.5-9B were post-trained with their official chat templates. Running them on raw concatenated prompts puts them out of distribution; OOD attention patterns are noisy importance signals. V1 wraps the scoring prompt in the model's official chat template and tags wrapper tokens with role `special` (excluded from both query and document positions).

### Cross-chunk length normalization

Without normalization, longer chunks accumulate more attention mass simply because they have more tokens. V1 normalizes per-chunk scores by `sqrt(num_doc_tokens)`, removing raw-length bias while still rewarding concentrated relevance.

### Per-layer hook + GPU offload

V1 extracts attention submatrices via per-layer forward hooks. Each layer's `[1, H, S, S]` tensor is reduced to `[H, |Q|, |D|]` immediately and freed before the next layer runs. On the H200 reference hardware (141 GB VRAM, 32 GB system RAM), the offload target is **GPU**, not CPU, because system RAM is the smaller resource.

### First-N baseline

The V1 reporting includes a First-N baseline: take the first B scoreable document-body tokens (segment-aware, backing off to a word-unit boundary on truncation). Without this baseline, "B=256 retains EM" cannot be distinguished from "any compression at this budget retains EM"; with it, the attention claim is falsifiable.

### Latency protocol

Latency numbers are noisy without a careful protocol. V1 uses median of 3 timed runs after 5 warmup runs, with `torch.cuda.synchronize()` before/after each timed segment, single-stream, single example at a time, on the same GPU.

## Knobs you can change

All in `configs/attention_compression.yaml`:

- `raw_top_k` — number of retrieved chunks compressed (default 10).
- `budgets` — list of B values to evaluate (default `[128, 256, 384, 512, 768, 1024]`).
- `chunk_max_fraction_of_budget` — per-chunk cap (default 0.40).
- `chunk_top_k_fraction` — fraction of scoreable tokens per chunk that contribute to chunk_score (default 0.10).
- `min_usable_layer_fraction` — failure threshold (default 0.50).
- `sink_exclusion.exclude_first_n_per_chunk` — first-N sink (default 4).
- `cross_chunk_normalization` — `sqrt_length` (default), `none`, `linear_length`, `zscore`.
- `word_unit_score_aggregation` — `max` (default), `sum`, `mean`.

## Limitations and known risks

1. **Attention as importance is heuristic, not proven.** It works empirically on memorization-heavy QA; results on multi-hop reasoning may vary.
2. **Multi-word entities (e.g. "New York City") are still split across word units.** Word-atomic deletion preserves single-word readability but can fragment named entities. V2 candidate: NER-aware unit grouping.
3. **Position bias persists past sink exclusion.** Tokens deeper into a long chunk still receive less raw attention than equally-relevant tokens earlier. Length normalization helps at the chunk level but not within-chunk.
4. **Hybrid Qwen3.5 architecture.** ~25% of layers (Gated DeltaNet) do not return standard attention. V1 skips them and aggregates over the remaining 75%; the 50% threshold guards against future degradation.
5. **Compression ceiling depends on retrieval quality.** If the top-K retrieval misses the gold span, no token-level deletion can recover it. Compression is an *attribution* problem, not a *retrieval* problem.
6. **rankify_compat prompt typo preserved.** The generation template has a missing period before `Question:`. V1 preserves this for backward comparability with prior numbers; V2 may fix it behind a flag.
7. **HotpotQA supporting-fact recall not evaluated in V1.** Span answers only.

## What this is not

- **Not ProphetKV.** ProphetKV recomputes selected KV-cache entries; this project deletes prompt tokens before generation.
- **Not LLMLingua.** LLMLingua learns a token-level compressor on top of an auxiliary LM; this project uses the live attention signal of the generator (or a separate scoring LM) directly.
- **Not retrieval-aware.** This project does not modify retrieval or reranking; it operates on the post-retrieval, post-rerank top-K.

## References

- ProphetKV: User-Query-Driven Selective Recomputation for Efficient KV Cache Reuse in Retrieval-Augmented Generation. arXiv:2602.02579.
- Qwen3 Technical Report. arXiv:2505.09388.
- StreamingLLM (attention sink phenomenon). Xiao et al. 2024.
- Retrieval Heads (specific heads carry the retrieval signal). Wu et al. 2024.
