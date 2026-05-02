"""Core data structures for the attention-compression pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import torch

SegmentRole = Literal[
    "instruction",
    "question_label",
    "query",
    "context_label",
    "metadata",
    "separator",
    "document",
    "answer_label",
    "special",
]


@dataclass
class Context:
    context_id: str
    text: str
    title: Optional[str] = None
    rank: Optional[int] = None
    rerank_score: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGExample:
    example_id: str
    question: str
    contexts: list[Context]
    answers: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PromptSegment:
    role: SegmentRole
    text: str
    chunk_id: Optional[str] = None
    chunk_rank: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenRecord:
    global_token_index: int
    token_id: int
    token_text: str
    role: SegmentRole
    chunk_id: Optional[str] = None
    chunk_rank: Optional[int] = None
    chunk_local_token_index: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    attention_score: Optional[float] = None
    sink_excluded: bool = False
    word_unit_id: Optional[int] = None
    is_word_start: bool = False
    kept: Optional[bool] = None
    removal_reason: Optional[str] = None


@dataclass
class TokenizedPrompt:
    input_ids: torch.LongTensor
    attention_mask: torch.LongTensor
    token_records: list[TokenRecord]
    query_positions: list[int]
    document_positions: list[int]
    sink_excluded_positions: list[int]
    doc_position_to_chunk: dict[int, str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttentionScoreResult:
    doc_scores: torch.Tensor
    per_layer_doc_scores: torch.Tensor
    usable_layers: list[int]
    skipped_layers: list[dict[str, Any]]
    query_tokens: list[str]
    document_tokens: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class WordUnit:
    unit_id: int
    chunk_id: str
    chunk_rank: int
    token_indices: list[int]
    text: str
    score: float
    is_first_in_chunk: bool = False


@dataclass
class SelectionResult:
    budget: int
    method: str
    kept_token_indices: set[int]
    dropped_token_indices: set[int]
    kept_word_unit_ids: set[int]
    dropped_word_unit_ids: set[int]
    chunk_allocations: dict[str, int]
    chunk_realized_token_counts: dict[str, int]
    chunk_quota_slack: dict[str, int]
    chunk_scores: dict[str, float]
    dropped_chunks: list[str]
    retained_chunks: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class CompressedChunk:
    chunk_id: str
    chunk_rank: int
    metadata_header: str
    compressed_text: str
    original_token_count: int
    compressed_token_count: int


@dataclass
class CompressedContext:
    text: str
    chunks: list[CompressedChunk]
    original_doc_token_count: int
    compressed_doc_token_count: int
    full_prompt_token_count: int
    dropped_chunks: list[str]


@dataclass
class CompressionResult:
    example_id: str
    model_id: str
    dataset: str
    method: str
    budget: int
    question: str
    answers: list[str]
    compressed_context: CompressedContext
    compressed_prompt: str
    prediction: str
    em: float
    f1: float
    token_records: list[TokenRecord]
    chunk_allocations: dict[str, int]
    chunk_quota_slack: dict[str, int]
    dropped_chunks: list[str]
    scoring_latency_s: float
    compression_latency_s: float
    generation_latency_s: float
    total_latency_s: float
    usable_layer_fraction: float
    diagnostics: dict[str, Any] = field(default_factory=dict)
