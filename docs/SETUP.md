# Setup

Install, configure, and run the attention-based prompt compression pipeline.

- For the algorithm itself: [WORKFLOW.md](WORKFLOW.md)
- For experiment numbers and caveats: [RESULTS.md](RESULTS.md)

## 1. Prerequisites

```text
Local-only mode:  NVIDIA GPU with >=24 GB VRAM (V1 reference: H200 141 GB)
Hybrid mode:      NVIDIA GPU with >=4 GB VRAM (scoring uses 0.5B model)
Python 3.10–3.13
transformers >= 4.45 (tested with 5.7)
PyTorch with CUDA matching the host driver
huggingface_hub authenticated (read-token); gated meta-llama models require
  having accepted the model license on the Hub.
```

Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install llmlingua          # optional: enables the LLMLingua-2 baseline
cp .env.example .env           # then paste your HuggingFace token into .env
```

The runner auto-loads `.env` and exports `HUGGINGFACE_TOKEN`/`HF_TOKEN` into the process. No `huggingface-cli login` step is needed.

On a JupyterLab session pinned to one GPU: to grow the allocation, re-launch the session with more GPUs/nodes selected at request time. Inside a running session you cannot grow the allocation.

## 2. Pipeline overview

```text
retrieval/reranking         (benchmark repo, unchanged)
       |
       v
top-K contexts              (default K = 10; configurable via --raw-top-k)
       |
       v
build scoring prompt        (Contexts -> Question; chat-template wrapped)
       |
       v
forward pass + per-layer    (output_attentions=True; eager backend; sink positions
attention extraction         excluded; DeltaNet layers skipped on Qwen3.5-9B)
       |
       v
score aggregation           (mean over heads -> sum over query tokens -> mean over usable layers)
       |
       v
word-unit grouping          (BPE subwords grouped by whitespace; max-aggregate per unit)
       |
       v
chunk-level allocation      (length-normalized chunk score; quotas under cap; greedy fill)
       |
       v
within-chunk selection      (top word units by score; partial words forbidden)
       |
       v
reconstruction              (detokenize kept units; preserve metadata; drop empty chunks)
       |
       v
generation prompt           (rankify_compat; Question before Contexts; chat template applied
                              if benchmark generation path uses it)
       |
       v
generate -> evaluate        (EM/F1; report per-budget table)
       |
       v
log + visualize             (sidecar JSONL; deletion CSV; token heatmap; word overlay;
                              chunk-allocation stacked bar)
```

## 3. Run

### Local-only (V1 mode — needs ~24 GB VRAM)

```bash
python scripts/run_attention_compression.py \
    --config configs/attention_compression.yaml \
    --dataset data/smoke/natural_questions.jsonl \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --budgets 128 256 384 512 768 1024 \
    --raw-top-k 10 \
    --output-dir outputs/attention_compression
```

### Hybrid mode (low-VRAM environments)

A small local model handles the attention-scoring forward pass; HF Inference Providers serve the larger generation models over HTTP. Set `generation.backend: hf_inference_api` and `scoring_model_id: <small_model>` in the YAML — see [configs/v50_hybrid.yaml](../configs/v50_hybrid.yaml).

```bash
python scripts/run_attention_compression.py \
    --config configs/v50_hybrid.yaml \
    --dataset data/smoke/natural_questions.jsonl \
    --dataset data/smoke/hotpotqa.jsonl \
    --output-dir outputs/v50_hybrid
```

The HF token is read from `.env` automatically. Generation latency in this mode is dominated by network round-trip + provider queueing, not GPU FLOPS — the `*_latency_*` columns are still emitted but should be interpreted accordingly.

### Building input JSONL

Real benchmark numbers require contexts produced by an actual retrieval+rerank pipeline written into a JSONL with the schema in [compression/benchmark_adapter.py](../compression/benchmark_adapter.py). For pipeline validation only:

```bash
python scripts/prepare_smoke_datasets.py --out-dir data/smoke --n 10 --top-k 5 \
    --datasets natural_questions hotpotqa
```

Multiple models or datasets are best invoked via the YAML config; the CLI flags override the YAML.

## 4. Full-dataset setup

The smoke datasets in `data/smoke/` (n=10) and `data/v20_topk5/` (n=20) are for sanity checks. To produce paper-grade numbers you need three things in place: real retrieval outputs, the full evaluation splits of NQ / TriviaQA / HotpotQA, and a GPU large enough to host the actual generator (or HF API quota for it).

### 4.1 Acquiring the full QA splits

Either pull from HuggingFace `datasets` directly, or use the upstream rankify benchmark dump if you have access. The schema produced by `scripts/prepare_smoke_datasets.py` is the source of truth:

```json
{
  "id": "nq_3517",
  "question": "Where was the first Coca-Cola sold?",
  "answers": ["Atlanta", "Atlanta, Georgia"],
  "contexts": [
    {"id": "doc_0", "title": "...", "text": "...", "rank": 1},
    {"id": "doc_1", "title": "...", "text": "...", "rank": 2},
    ...
  ]
}
```

`contexts` must already be the output of your retrieval+rerank pipeline (top-K passages ranked by relevance). The compression method does not perform retrieval itself — it operates on whatever your retriever delivered.

### 4.2 Building full datasets

To build full-split JSONL files (NQ test = 3610, TriviaQA dev = 7993, HotpotQA dev = 7405):

```bash
# All three datasets, full splits, top_k=10 (V1 spec default)
python scripts/prepare_smoke_datasets.py \
    --out-dir data/full \
    --n 99999 \
    --top-k 10 \
    --datasets natural_questions hotpotqa
# (TriviaQA prep needs a config switch — see scripts/prepare_smoke_datasets.py:
# the rc.web.nocontext config has no contexts; use rc.web instead.)
```

For real retrieval, either:
- Pre-run a retriever (DPR, BM25, ColBERT, etc.) over the corpus and save its top-K output to JSONL with the schema above, **or**
- Vendor the rankify benchmark's pre-retrieved JSONL dumps into `data/full/`.

### 4.3 Hardware sizing for full runs

| Dataset | Examples | top_k | Generator | Wall-clock estimate |
|---------|----------|-------|-----------|---------------------|
| NQ test | 3610 | 10 | Llama-3.1-8B local | ~6-8h on 1× H200 |
| NQ test | 3610 | 10 | Llama-3.1-8B HF API | ~3-5h (rate-limited by provider queue) |
| TriviaQA dev | 7993 | 10 | Llama-3.1-8B local | ~14-18h |
| HotpotQA dev | 7405 | 10 | Llama-3.1-8B local | ~13-17h |
| All 3 datasets × Llama + Qwen3.5 + Gemma-4 (HF API) | ~19000 | 10 | 3 generators | ~1-2 days end-to-end |

For local-mode (uncompromised V1) on the full split, you need a dedicated GPU with **≥24 GB free VRAM** for an 8B model and **≥40 GB** for a 27B+ model. On a shared cluster like NCSA DeltaAI, request the session with the right number of GPUs **at launch time** — you cannot grow the allocation inside a running session.

### 4.4 Determinism for reproducible numbers

`do_sample=False`, `cudnn_deterministic=true`, `use_deterministic_algorithms=true`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` are all set by default. Two runs on the same GPU + the same `transformers` version should produce identical EM/F1.

For HF Inference API generation, **determinism is not guaranteed** — providers route requests to different replicas and batching/quantization may differ across calls. Local-only mode is required if you need bitwise-reproducible numbers.

### 4.5 Resuming a long run

Per-example results are appended to `outputs/<run>/<model>/<dataset>/results.jsonl` as they complete. If a run aborts (OOM, wall-clock limit, network), the next launch with the same `--output-dir` will overwrite — there is no automatic resume yet. Workaround: shard your dataset JSONL by example ID range and run shards in parallel via separate `--output-dir`s, then merge.

### 4.6 Output volume on the full sweep

For 3 generators × 3 datasets × 6 budgets × ~6500 examples × 9 method/budget combos ≈ **3 million** result rows. `attention_compression.jsonl` (per-token sidecar) is ~1 MB per example, so plan for **~6 GB per (model, dataset) combo** of sidecar data alone if you keep visualizations on. Set `visualization.enable: false` and `logging.save_sidecar_jsonl: false` for paper-final runs unless you need the audit trail.

## 4. Reading results

The runner produces:

```text
outputs/attention_compression/{model_id}/{dataset}/
    results.jsonl                        # repo-native schema row per (example, method, budget)
    attention_compression.jsonl          # V1 sidecar: per-token scores, allocations, dropped chunks, diagnostics
    deletion_audit.csv                   # one row per word unit
    failures.jsonl                       # per-example failure log
    visualizations/{example_id}/{budget}/
        attention_heatmap.png            # token-level
        attention_heatmap_zoom.png       # question x top-50 doc tokens
        token_overlay.md                 # word-level overlay (markdown, dropped words ~~strikethrough~~)
        token_overlay.png                # word-level overlay (PNG, kept words colored by score)
        chunk_allocation.png             # stacked bar over budgets
        compressed_prompt.txt
        raw_prompt.txt
```

The aggregate result table includes columns:

```text
model | dataset | method | budget | num_examples
mean_original_doc_tokens
mean_compressed_doc_tokens
mean_full_prompt_tokens                  # distinct from B; includes instruction + chat template + question
mean_compression_ratio_doc_tokens        # B-relative
mean_compression_ratio_full_prompt
EM | F1
scoring_latency_median
compression_latency_median
generation_latency_median
total_latency_median
chunks_dropped_mean
usable_layer_fraction_mean
failure_rate
```

Method labels:

- `Raw top-{k}` — uncompressed top-K.
- `attention_token_compression` at each B — the V1 method.
- `first_n_top_{k}` at each B — first-N tokens baseline.

`{k}` reflects the runtime `raw_top_k` setting.

## 5. Tuning the budget

`B` is a global retained-context-token budget over the concatenated top-K chunks. It does NOT count the instruction, chat-template wrapper, question, metadata headers, separators, or the `Answer:` label. Those are summed separately into `full_prompt_tokens`.

Practical guidance:

- For NQ with K=10 and ~150 doc tokens per chunk (1500 total): B=512 keeps ~34% of original; B=128 keeps ~9%.
- Compression ratio is most informative when reported relative to *original doc tokens at the same K*. Changing K changes the ceiling.
- Watch the `mean_full_prompt_tokens` column: a small B does not always produce a small prompt because the chat-template wrapper has fixed cost.
- Generation latency mostly tracks `mean_full_prompt_tokens`, not B alone.

## 6. Reproducing published numbers

Determinism is enabled by default (`do_sample=False`, `cudnn_deterministic=True`, `use_deterministic_algorithms=True`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`). Two runs on the same GPU model and the same `transformers` version should produce identical EM/F1.

If `transformers` version changes or you switch GPUs, expect minor numerical drift; rerun with the same config to verify within ±0.5 EM.

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `output_attentions=True` returns `None` | FlashAttention 2 active | Force `attn_implementation="eager"` |
| `InsufficientLayersError` on Qwen3.5-9B | DeltaNet layers proportion changed in a transformers update | Lower `min_usable_layer_fraction` if intentional, or pin transformers |
| OOM during scoring | Long context + low-VRAM GPU | Set `attention_buffer_target: cpu` and watch system RAM |
| Failure rate > 1% | Per-example bugs, malformed inputs, NaN scores | Inspect `failures.jsonl`; common cause is empty contexts or empty question |
| `<think>` blocks in Qwen3.5 outputs | `enable_thinking` not honored | Verify `transformers >= 4.45`; the post-processing strip is automatic |
| `git ls-files plan/` is non-empty | `.gitignore` not staged before plan/ | Stage `.gitignore` first; remove plan/ tracking with `git rm -r --cached plan/` |
