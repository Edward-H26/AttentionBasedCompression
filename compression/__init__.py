"""ProphetKV-inspired query-attention prompt compression for RAG."""

from compression.config import CompressionConfig, load_config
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
)

__all__ = [
    "AttentionScoreResult",
    "CompressedChunk",
    "CompressedContext",
    "CompressionConfig",
    "CompressionResult",
    "Context",
    "PromptSegment",
    "RAGExample",
    "SelectionResult",
    "TokenizedPrompt",
    "TokenRecord",
    "load_config",
]

__version__ = "0.1.0"
