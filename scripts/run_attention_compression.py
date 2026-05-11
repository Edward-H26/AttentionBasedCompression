"""CLI entry point: load config, examples, run pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import os

from compression.utils import load_dotenv_into_environ
load_dotenv_into_environ(REPO_ROOT)

from compression.benchmark_adapter import adapt_iterable
from compression.config import load_config
from compression.data_types import RAGExample
from compression.orchestrator import run_pipeline
from compression.utils import read_jsonl


def _load_examples(dataset_arg: str, top_k: int) -> list[RAGExample]:
    p = Path(dataset_arg)
    if p.exists():
        rows = read_jsonl(p) if p.suffix == ".jsonl" else json.loads(p.read_text())
        if isinstance(rows, dict):
            rows = rows.get("data", []) or rows.get("examples", [])
    else:
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_arg}. Provide a JSONL or JSON file with examples; "
            "the upstream benchmark repo's dataset loader should be wired into this CLI."
        )
    return adapt_iterable(rows, top_k=top_k)


def _verify_environment() -> None:
    try:
        import transformers
    except ImportError:
        raise RuntimeError("transformers is not installed. pip install transformers>=4.45.")
    version = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    if version < (4, 45):
        raise RuntimeError(
            f"transformers >= 4.45 required for chat-template enable_thinking kwarg; "
            f"found {transformers.__version__}."
        )
    try:
        from huggingface_hub import HfApi
        HfApi().whoami()
    except Exception as exc:
        print(
            f"warning: huggingface_hub whoami() failed ({exc}); gated models like "
            f"meta-llama/Llama-3.1-8B-Instruct may fail to load.",
            file=sys.stderr,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="ProphetKV-inspired attention prompt compression for RAG.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--dataset", action="append", required=True,
                        help="Dataset name or path; can be specified multiple times.")
    parser.add_argument("--model", action="append",
                        help="Override generation model IDs from config (repeatable).")
    parser.add_argument("--scoring-model", help="Override scoring_model_id (small local model).")
    parser.add_argument("--backend", choices=["local", "hf_inference_api"],
                        help="Override generation.backend.")
    parser.add_argument("--max-new-tokens", type=int, help="Override generation.max_new_tokens.")
    parser.add_argument("--budgets", nargs="+", type=int, help="Override budget list.")
    parser.add_argument("--raw-top-k", type=int, help="Override raw_top_k.")
    parser.add_argument("--output-dir", help="Override output directory.")
    parser.add_argument("--skip-env-check", action="store_true",
                        help="Skip transformers/HF auth checks.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print resolved config and exit without running.")
    args = parser.parse_args()

    if not args.skip_env_check:
        _verify_environment()

    config = load_config(args.config)
    if args.model:
        config.models = list(args.model)
    if args.scoring_model:
        config.scoring_model_id = args.scoring_model
    if args.backend:
        config.generation.backend = args.backend
    if args.max_new_tokens is not None:
        config.generation.max_new_tokens = args.max_new_tokens
    if args.budgets:
        config.budgets = list(args.budgets)
    if args.raw_top_k is not None:
        config.raw_top_k = args.raw_top_k
    output_root = Path(args.output_dir) if args.output_dir else Path(config.logging.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("Resolved config:")
        print(f"  models             = {config.models}")
        print(f"  scoring_model_id   = {config.scoring_model_id}")
        print(f"  generation.backend = {config.generation.backend}")
        print(f"  budgets            = {config.budgets}")
        print(f"  raw_top_k          = {config.raw_top_k}")
        print(f"  max_new_tokens     = {config.generation.max_new_tokens}")
        print(f"  datasets           = {args.dataset}")
        print(f"  output_dir         = {output_root}")
        return 0

    examples_by_dataset: dict[str, list[RAGExample]] = {}
    for ds in args.dataset:
        examples = _load_examples(ds, top_k=config.raw_top_k)
        ds_name = Path(ds).stem if Path(ds).exists() else ds
        examples_by_dataset[ds_name] = examples

    summary = run_pipeline(config, examples_by_dataset, output_root)

    summary_path = output_root / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
