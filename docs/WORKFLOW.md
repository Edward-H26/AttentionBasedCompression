# Workflow

End-to-end walkthrough of running attention-based prompt compression on a RAG benchmark.

## 1. Prerequisites

```text
NVIDIA GPU with >=24 GB VRAM (V1 reference: H200 141 GB)
Python 3.10+
transformers >= 4.45
PyTorch with CUDA matching the host driver
huggingface_hub authenticated for gated meta-llama models
```

Install:

```bash
pip install -r requirements.txt
huggingface-cli login
```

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

```bash
python scripts/run_attention_compression.py \
    --config configs/attention_compression.yaml \
    --dataset natural_questions \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --budgets 128 256 384 512 768 1024 \
    --raw-top-k 10 \
    --output-dir outputs/attention_compression
```

Multiple models or datasets are best invoked via the YAML config; the CLI flags override the YAML.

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
        token_overlay.html               # word-level overlay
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
