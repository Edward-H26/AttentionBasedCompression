# AttentionBasedCompression

ProphetKV-inspired query-attention prompt compression for retrieval-augmented generation.

This repository contains a reusable Python package and CLI that compress RAG prompts by deleting low-importance document tokens under a global retained-context-token budget `B`. The importance signal is the attention paid by literal user-question tokens to document-body tokens, aggregated across all usable layers of a Hugging Face causal LM.

The method is **inspired by**, but does not implement, ProphetKV's KV-cache recomputation. ProphetKV uses query-driven token prioritization to select tokens for selective KV-cache recomputation; this project adapts the same query-attention signal to *prompt-token deletion before generation*.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env       # then paste your HuggingFace token into .env
```

`.env` is read by the pipeline (`compression.inference_api.load_hf_token_from_env`) and is gitignored. The token authenticates HF dataset/model downloads and the optional HF Inference API generation backend.

### Local-only mode (default)

The model in `--model` runs both the attention-scoring forward pass and answer generation locally. This is the original mode and reproduces the V1 numbers; needs ~24 GB+ VRAM for an 8B model.

```bash
python scripts/run_attention_compression.py \
    --config configs/attention_compression.yaml \
    --dataset data/smoke/natural_questions.jsonl \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --budgets 128 256 384 512 768 1024 \
    --output-dir outputs/attention_compression
```

### Hybrid mode (small local scorer + HF Inference API generator)

For environments without enough VRAM to host an 8B+ generation model. Set `generation.backend: hf_inference_api` and `scoring_model_id` in the YAML; the small local model computes attention scores, and each model in `models:` is called over HTTP for answer generation. See [configs/v50_hybrid.yaml](configs/v50_hybrid.yaml).

```bash
python scripts/run_attention_compression.py \
    --config configs/v50_hybrid.yaml \
    --dataset data/smoke/natural_questions.jsonl \
    --dataset data/smoke/hotpotqa.jsonl \
    --output-dir outputs/v50_hybrid
```

### Refinement driver

Run the one refinement that survived the sweep (`R2 layer_subset=late_half`):

```bash
python scripts/run_refinement_rounds.py    # writes outputs/refine/R2_late_half_layers/
```

See [docs/RESULTS.md](docs/RESULTS.md) for the R1-vs-R2 comparison.

### Building smoke-test datasets

The repo does not bundle retrieval outputs. To build a small JSONL for pipeline validation:

```bash
python scripts/prepare_smoke_datasets.py --out-dir data/smoke --n 10 --top-k 5 \
    --datasets natural_questions hotpotqa
```

Real benchmark numbers require contexts produced by an actual retrieval+rerank pipeline, written to JSONL with the schema in [compression/benchmark_adapter.py](compression/benchmark_adapter.py).

## Documentation

- [docs/SETUP.md](docs/SETUP.md) — install, configure, run, full-dataset setup, hardware sizing.
- [docs/WORKFLOW.md](docs/WORKFLOW.md) — method, algorithm stage by stage, R2 refinement, design rationale, knobs, references.
- [docs/RESULTS.md](docs/RESULTS.md) — measured numbers (R1 baseline + R2 refinement), caveats, when not to use this method.
- [docs/README.md](docs/README.md) — docs index.
- [notebooks/results.ipynb](notebooks/results.ipynb) — full results dashboard with inline figures.
- [notebooks/preliminary.ipynb](notebooks/preliminary.ipynb) — hand-picked-example debugging.

## Public API

```python
from compression import (
    # data types
    Context, RAGExample, CompressionResult,
    # config
    CompressionConfig, load_config,
    # core algorithm
    AttentionScorer, allocate_and_select, group_word_units,
    tokenize_segments, build_scoring_segments, build_generation_prompt,
    # generation backends
    run_generation, HFInferenceGenerator,
    # pipeline + eval
    run_pipeline, best_em_f1,
)
from compression.protocols import Generator       # structural typing
```

`import compression` is cheap — heavy modules (torch / transformers) only load when you access a symbol that needs them (PEP 562 lazy resolution).

## Hardware

V1 is built and tested on:

```text
NVIDIA H200, 141 GB VRAM
10 CPUs, 32 GB system RAM
```

| Mode | Min VRAM (per GPU) | Notes |
|------|--------------------|-------|
| Local-only, 8B model | ~24 GB | original V1 path; scoring + generation on the same GPU |
| Hybrid (small local scorer + HF API gen) | ~4 GB | scoring uses Qwen2.5-0.5B-Instruct; generation hits HF Inference Providers |

## Models

Generation models invoked over HF Inference API (verified reachable on 2026-05):

```text
meta-llama/Llama-3.1-8B-Instruct
Qwen/Qwen3.5-9B          (with chat_template_kwargs={enable_thinking: False})
google/gemma-4-26B-A4B-it
```

Scoring model (small, local) used for the attention forward pass in hybrid mode:

```text
Qwen/Qwen2.5-0.5B-Instruct  (~1 GB)
Qwen/Qwen3.5-0.8B           (~1.7 GB; tighter under shared-GPU contention)
```

`scripts/probe_hf_inference.py` re-checks the live serving list against your token.

## Datasets

```text
Natural Questions (NQ)
TriviaQA
HotpotQA (span answers only in V1)
```

This repo does not bundle retrieved-context dumps. For pipeline validation, build a tiny synthetic JSONL with [scripts/prepare_smoke_datasets.py](scripts/prepare_smoke_datasets.py). For benchmark numbers, plug in the JSONL output of an upstream retrieval+rerank pipeline matching the schema in [compression/benchmark_adapter.py](compression/benchmark_adapter.py).

## License and attribution

Method inspired by [ProphetKV (arXiv 2602.02579)](https://arxiv.org/abs/2602.02579). Implementation built on top of [Hugging Face Transformers](https://huggingface.co/docs/transformers).
