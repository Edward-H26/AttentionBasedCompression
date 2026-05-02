# AttentionBasedCompression

ProphetKV-inspired query-attention prompt compression for retrieval-augmented generation.

This repository contains a reusable Python package and CLI that compress RAG prompts by deleting low-importance document tokens under a global retained-context-token budget `B`. The importance signal is the attention paid by literal user-question tokens to document-body tokens, aggregated across all usable layers of a Hugging Face causal LM.

The method is **inspired by**, but does not implement, ProphetKV's KV-cache recomputation. ProphetKV uses query-driven token prioritization to select tokens for selective KV-cache recomputation; this project adapts the same query-attention signal to *prompt-token deletion before generation*.

## Quick start

```bash
pip install -r requirements.txt
huggingface-cli login   # required for gated meta-llama models

python scripts/run_attention_compression.py \
    --config configs/attention_compression.yaml \
    --dataset natural_questions \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --budgets 128 256 384 512 768 1024 \
    --output-dir outputs/attention_compression
```

## Documentation

- [docs/WORKFLOW.md](docs/WORKFLOW.md) — end-to-end pipeline walkthrough (setup, run, read results, tune budget).
- [docs/FEATURE.md](docs/FEATURE.md) — method overview (motivation, algorithm, design decisions, knobs, limitations).
- [docs/README.md](docs/README.md) — docs index.
- [notebooks/preliminary.ipynb](notebooks/preliminary.ipynb) — exploratory testing and visualization (heatmaps, overlays, chunk-allocation curves).

## Hardware

V1 is built and tested on:

```text
NVIDIA H200, 141 GB VRAM
10 CPUs, 32 GB system RAM
```

Minimum compatible hardware: any GPU with 24 GB+ VRAM that supports `attn_implementation="eager"` and bf16 inference.

## Models supported in V1

```text
meta-llama/Llama-3.1-8B-Instruct
Qwen/Qwen3.5-9B
```

## Datasets

```text
Natural Questions (NQ)
TriviaQA
HotpotQA (span answers only in V1)
```

## License and attribution

Method inspired by [ProphetKV (arXiv 2602.02579)](https://arxiv.org/abs/2602.02579). Implementation built on top of [Hugging Face Transformers](https://huggingface.co/docs/transformers).
