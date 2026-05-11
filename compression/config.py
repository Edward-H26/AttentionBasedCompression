"""YAML config loading for the compression pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class SinkExclusionConfig:
    exclude_bos: bool = True
    exclude_first_n_per_chunk: int = 4
    exclude_metadata_adjacent: bool = True


@dataclass
class ScoringConfig:
    mode: str = "full_prompt"
    attn_implementation: str = "eager"
    dtype: str = "bfloat16"
    device_map: str = "auto"
    use_chat_template: bool = True
    qwen_disable_thinking: bool = True
    query_token_policy: str = "literal_question_standalone_tokenize"
    layer_policy: str = "all_usable_layers"
    # Restrict the layers used in score aggregation:
    #   "all"       — use every usable layer (V1 default)
    #   "late_half" — use only the second half of usable layers (retrieval-head bias)
    #   "early_half" — diagnostic: use only the first half
    layer_subset: str = "all"
    layer_aggregation: str = "mean"
    # head_aggregation modes:
    #   "mean"        — average over all heads (V1 default)
    #   "max"         — take max over heads per (q, d)
    #   "top_k_mean"  — average the top-K heads ranked by their per-(q,d) score; K = head_top_k
    head_aggregation: str = "mean"
    head_top_k: int = 3
    # query_aggregation modes:
    #   "sum"  — sum over query tokens (V1 default; rewards consistent attention)
    #   "mean" — average over query tokens
    #   "max"  — peak attention from any single query token
    query_aggregation: str = "sum"
    min_usable_layer_fraction: float = 0.50
    per_layer_hook_aggregation: bool = True
    attention_buffer_target: str = "gpu"
    hybrid_architecture_handling: str = "skip_non_standard_layers"
    sink_exclusion: SinkExclusionConfig = field(default_factory=SinkExclusionConfig)


@dataclass
class CompressionStageConfig:
    budget_semantics: str = "document_body_tokens_only"
    cross_chunk_normalization: str = "sqrt_length"
    chunk_top_k_fraction: float = 0.10
    chunk_top_k_min: int = 1
    chunk_top_k_max: int = 32
    chunk_min_tokens: int = 0
    chunk_max_fraction_of_budget: float = 0.40
    word_atomic: bool = True
    word_unit_score_aggregation: str = "max"
    use_ellipsis: bool = False
    preserve_metadata_for_retained_chunks: bool = True


@dataclass
class BaselineConfig:
    first_n: bool = True
    # LLMLingua-2 (Pan et al. 2024). When True, the orchestrator loads the
    # PromptCompressor once per pipeline run and evaluates it as a side-by-side
    # baseline at every budget B. Adds ~500 MB GPU + ~1-3 s/example.
    llmlingua2: bool = False
    llmlingua2_model_id: str = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"


@dataclass
class GenerationConfig:
    prompt_template: str = "rankify_compat"
    preserve_rankify_typo: bool = True
    do_sample: bool = False
    num_beams: int = 1
    max_new_tokens: int = 64
    strip_qwen_think_tags: bool = True
    backend: str = "local"  # "local" or "hf_inference_api"


@dataclass
class LatencyConfig:
    warmup_runs: int = 5
    timed_runs: int = 3
    reduction: str = "median"
    cuda_synchronize: bool = True
    single_stream: bool = True


@dataclass
class FailurePolicyConfig:
    per_example_skip: bool = True
    abort_threshold_fraction: float = 0.01
    attempted_floor_for_threshold: int = 50


@dataclass
class LoggingConfig:
    output_dir: str = "outputs/attention_compression"
    save_native_schema: bool = True
    save_sidecar_jsonl: bool = True
    save_deletion_audit_csv: bool = True
    save_failures_jsonl: bool = True


@dataclass
class VisualizationConfig:
    enable: bool = True
    examples: str = "first_10_plus_failures"
    attention_heatmap_unit: str = "token"
    deletion_overlay_unit: str = "word"
    chunk_allocation_chart: str = "stacked_bar_over_budgets"


@dataclass
class DeterminismConfig:
    do_sample: bool = False
    cudnn_deterministic: bool = True
    use_deterministic_algorithms: bool = True
    cublas_workspace_config: str = ":4096:8"


@dataclass
class CompressionConfig:
    method_name: str = "attention_token_compression"
    raw_top_k: int = 10
    budgets: list[int] = field(default_factory=lambda: [128, 256, 384, 512, 768, 1024])
    # Models that produce predictions and EM/F1 numbers. With backend="local"
    # they are loaded onto the GPU. With backend="hf_inference_api" they are
    # called over HTTP via huggingface_hub.InferenceClient.
    models: list[str] = field(default_factory=lambda: [
        "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen3.5-9B",
    ])
    # Optional: when set, this (small, local) model is used for the
    # attention-scoring forward pass instead of each model in `models`.
    # Required when backend="hf_inference_api" because the API does not
    # expose attention weights.
    scoring_model_id: Optional[str] = None
    datasets: list[str] = field(default_factory=lambda: [
        "natural_questions",
        "triviaqa",
        "hotpotqa",
    ])
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    compression: CompressionStageConfig = field(default_factory=CompressionStageConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    latency: LatencyConfig = field(default_factory=LatencyConfig)
    failure_policy: FailurePolicyConfig = field(default_factory=FailurePolicyConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    determinism: DeterminismConfig = field(default_factory=DeterminismConfig)
    evaluate_budgets_order: str = "largest_first"

    def label_raw_baseline(self) -> str:
        return f"raw_top_{self.raw_top_k}"

    def label_first_n_baseline(self) -> str:
        return f"first_n_top_{self.raw_top_k}"


def _merge_dataclass(target: Any, source: dict[str, Any]) -> Any:
    if not isinstance(source, dict):
        return source
    if not hasattr(target, "__dataclass_fields__"):
        return source
    fields = target.__dataclass_fields__
    for key, value in source.items():
        if key not in fields:
            continue
        current = getattr(target, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            setattr(target, key, _merge_dataclass(current, value))
        else:
            setattr(target, key, value)
    return target


def load_config(path: str | Path) -> CompressionConfig:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = CompressionConfig()
    return _merge_dataclass(cfg, raw)
