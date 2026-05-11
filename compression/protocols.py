"""Structural typing for pluggable pipeline stages.

These Protocols let outside code (notebooks, custom drivers, future generation
backends) plug into the pipeline without subclassing.

Importing this module is cheap — no torch / transformers dependency.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Generator(Protocol):
    """Anything that turns a (question, compressed_context) pair into an answer.

    The orchestrator's `generate_fn` accepts any callable matching this Protocol.
    Both the local-model path (`compression.generation.run_generation` wrapped in
    a closure) and the HF Inference API path (`compression.inference_api.HFInferenceGenerator`)
    conform — no shared base class needed.
    """

    def __call__(self, question: str, compressed_context: str) -> tuple[str, str, int]:
        """Return (prediction_text, raw_prompt_text, full_prompt_token_count)."""
        ...


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimum tokenizer surface used by the pipeline.

    A duck-typed subset of `transformers.PreTrainedTokenizer{,Fast}`. Useful for
    callers that want to plug a custom tokenizer (e.g., a tiktoken-backed wrapper
    for closed-weight models) into the budget accounting paths.
    """

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs: Any) -> list[int]: ...
    def decode(self, token_ids: list[int], **kwargs: Any) -> str: ...
    def convert_ids_to_tokens(self, ids: int | list[int]) -> Any: ...

    @property
    def pad_token_id(self) -> int | None: ...

    @property
    def eos_token_id(self) -> int | None: ...
