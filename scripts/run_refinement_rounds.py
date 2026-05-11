"""Sweep scoring-knob configurations across rounds, each writing to its own dir.

Each round patches a fresh `CompressionConfig` and runs the pipeline. Output
under `outputs/refine/R{n}_{label}/`. Skip Gemma-4 (GPU contention causes
OOM on the scorer model).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from compression.utils import load_dotenv_into_environ, read_jsonl
load_dotenv_into_environ(REPO_ROOT)
os.environ.setdefault("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from compression.benchmark_adapter import adapt_iterable
from compression.config import load_config
from compression.orchestrator import run_pipeline


# Refinement rounds explored:
#   R2 — layer_subset=late_half: use only the second half of usable layers.
#        Robust across (Llama, Qwen3.5) × (NQ, HotpotQA) × top_k ∈ {3, 5}.
#        Recommended default after the sweep.
#
# Earlier rounds (R3 top_k_mean heads, R4 chunk_top_k_fraction=0.25, R5 combined)
# were evaluated and removed: they were positive at top_k=3 but regressed at
# top_k=5. The corresponding scoring knobs (head_aggregation=top_k_mean,
# chunk_top_k_fraction) remain in the config for callers who want to retry
# them — they just are not run by default. See docs/RESULTS.md for the
# numerical evidence that motivated dropping R3-R5.
ROUNDS = [
    ("R2_late_half_layers",
     lambda c: setattr(c.scoring, "layer_subset", "late_half")),
]


def main() -> int:
    base_config_path = REPO_ROOT / "configs" / "v50_self_attention.yaml"
    datasets = {
        "natural_questions": REPO_ROOT / "data" / "v20_topk5" / "natural_questions.jsonl",
        "hotpotqa": REPO_ROOT / "data" / "v20_topk5" / "hotpotqa.jsonl",
    }

    examples_by_dataset = {
        name: adapt_iterable(read_jsonl(p), top_k=5)
        for name, p in datasets.items()
    }

    for label, mutate in ROUNDS:
        print(f"\n=== {label} ===\n", flush=True)
        config = load_config(base_config_path)
        # restrict to Llama + Qwen3.5 (Gemma OOMs under contention)
        config.models = [m for m in config.models if "gemma" not in m.lower()]
        # NOTE: top_k=5 (matches R1 baseline for apples-to-apples comparison).
        # Use the smallest scoring model and CPU-buffer the attention tensors so
        # long-passage examples (HotpotQA) don't OOM on the scorer.
        config.scoring_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        # GPU buffer is faster and produced higher example completion than CPU offload.
        # Long-passage HotpotQA examples may still OOM under shared-GPU contention;
        # multiple invocations of this script will fill in different subsets.
        config.scoring.attention_buffer_target = "gpu"
        config.raw_top_k = 5
        config.budgets = [128, 256, 384, 512]
        # patch
        mutate(config)
        out_dir = REPO_ROOT / "outputs" / "refine" / label
        config.logging.output_dir = str(out_dir)
        config.visualization.enable = False  # speed up rounds
        # Loose abort threshold; goal is full per-example coverage that matches
        # R1's n=20. Per-example failure handler still skips broken examples.
        config.failure_policy.abort_threshold_fraction = 0.95
        # re-run
        if out_dir.exists():
            for p in out_dir.rglob("*"):
                if p.is_file():
                    p.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            summary = run_pipeline(config, examples_by_dataset, out_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"  {label} ABORTED: {exc!s}", flush=True)
            continue
        elapsed = time.perf_counter() - t0
        (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
        completed = sum(d.get("completed", 0) for ds in summary.get("models", {}).values()
                        for d in ds.values())
        failed = sum(d.get("failed", 0) for ds in summary.get("models", {}).values()
                     for d in ds.values())
        print(f"  {label}: {completed} completed / {failed} failed in {elapsed:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
