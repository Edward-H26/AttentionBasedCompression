"""ProphetKV-inspired query-attention prompt compression for RAG.

This package exposes a compact public surface:

    from compression import (
        # data
        Context, RAGExample, CompressionResult,
        # config
        CompressionConfig, load_config,
        # core algorithm
        AttentionScorer, allocate_and_select, group_word_units,
        # generation backends
        run_generation, HFInferenceGenerator,
        # pipeline
        run_pipeline,
        # eval
        best_em_f1,
    )

Most heavy modules (`AttentionScorer`, `HFInferenceGenerator`, `run_pipeline`,
etc.) are resolved lazily via PEP 562 `__getattr__`, so importing `compression`
itself is cheap. Note: torch IS imported eagerly today because
`compression.data_types` declares `torch.Tensor` field annotations — fixing
that would mean moving the annotations behind `if TYPE_CHECKING:`, which is
left for a follow-up.
"""

from compression.config import (
    CompressionConfig,
    GenerationConfig,
    ScoringConfig,
    SinkExclusionConfig,
    load_config,
)
from compression.data_types import (
    AttentionScoreResult,
    CompressedChunk,
    CompressedContext,
    CompressionResult,
    Context,
    PromptSegment,
    RAGExample,
    SelectionResult,
    TokenizedPrompt,
    TokenRecord,
    WordUnit,
)
from compression.evaluation import best_em_f1, normalize_answer
from compression.failure_policy import FailureRateExceeded, FailureTracker
from compression.utils import (
    iter_jsonl,
    load_dotenv_into_environ,
    read_jsonl,
    repo_root_from,
    safe_model_dir,
    write_jsonl,
)

# Lazy re-exports: heavy modules (torch, transformers) are only pulled when
# the symbol is actually accessed. This keeps `import compression` cheap.
from importlib import import_module as _import_module
from typing import TYPE_CHECKING as _TYPE_CHECKING

_LAZY: dict[str, str] = {
    "AttentionScorer": "compression.attention_scorer",
    "load_model_and_tokenizer": "compression.attention_scorer",
    "first_n_baseline": "compression.baselines",
    "adapt_example": "compression.benchmark_adapter",
    "adapt_iterable": "compression.benchmark_adapter",
    "allocate_and_select": "compression.budget_allocator",
    "run_generation": "compression.generation",
    "strip_think_tags": "compression.generation",
    "HFInferenceGenerator": "compression.inference_api",
    "load_hf_token_from_env": "compression.inference_api",
    "run_pipeline": "compression.orchestrator",
    "build_generation_prompt": "compression.prompt_segments",
    "build_scoring_segments": "compression.prompt_segments",
    "tokenize_segments": "compression.token_mapping",
    "validate_causal_order": "compression.token_mapping",
    "group_word_units": "compression.word_units",
}


def __getattr__(name: str):  # PEP 562 module __getattr__
    if name in _LAZY:
        mod = _import_module(_LAZY[name])
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'compression' has no attribute {name!r}")


if _TYPE_CHECKING:  # type checkers see real symbols, not the lazy proxy
    from compression.attention_scorer import AttentionScorer, load_model_and_tokenizer
    from compression.baselines import first_n_baseline
    from compression.benchmark_adapter import adapt_example, adapt_iterable
    from compression.budget_allocator import allocate_and_select
    from compression.generation import run_generation, strip_think_tags
    from compression.inference_api import HFInferenceGenerator, load_hf_token_from_env
    from compression.orchestrator import run_pipeline
    from compression.prompt_segments import build_generation_prompt, build_scoring_segments
    from compression.protocols import Generator, TokenizerLike
    from compression.token_mapping import tokenize_segments, validate_causal_order
    from compression.word_units import group_word_units


__all__ = [
    # data types
    "AttentionScoreResult",
    "CompressedChunk",
    "CompressedContext",
    "CompressionResult",
    "Context",
    "PromptSegment",
    "RAGExample",
    "SelectionResult",
    "TokenizedPrompt",
    "TokenRecord",
    "WordUnit",
    # config
    "CompressionConfig",
    "GenerationConfig",
    "ScoringConfig",
    "SinkExclusionConfig",
    "load_config",
    # eval + policy
    "best_em_f1",
    "normalize_answer",
    "FailureRateExceeded",
    "FailureTracker",
    # utils (cheap; safe to import eagerly)
    "iter_jsonl",
    "load_dotenv_into_environ",
    "read_jsonl",
    "repo_root_from",
    "safe_model_dir",
    "write_jsonl",
    # lazy heavy symbols (resolved via __getattr__)
    "AttentionScorer",
    "HFInferenceGenerator",
    "adapt_example",
    "adapt_iterable",
    "allocate_and_select",
    "build_generation_prompt",
    "build_scoring_segments",
    "first_n_baseline",
    "group_word_units",
    "load_hf_token_from_env",
    "load_model_and_tokenizer",
    "run_generation",
    "run_pipeline",
    "strip_think_tags",
    "tokenize_segments",
    "validate_causal_order",
]

__version__ = "0.2.0"
