"""LLMLingua-2 baseline (Pan et al. 2024, Microsoft).

A token-level classifier-based compressor: a small encoder model
(`microsoft/llmlingua-2-xlm-roberta-large-meetingbank` by default) is fine-tuned
to predict per-token keep/drop labels. Compresses by retaining the highest-
probability "keep" tokens up to a target token budget.

Different paradigm from `attention_token_compression`:
  - LLMLingua-2: trained classifier; no chunk allocation; tokenizer is
    xlm-roberta-large.
  - This repo's attention method: live attention from the generator;
    sqrt-length-normalized chunk allocation; tokenizer is the generator's.

Both are exposed as side-by-side methods so the user can compare paradigms
on the same dataset, generator, and budget B.

Reference: https://github.com/microsoft/LLMLingua
"""

from __future__ import annotations

from typing import Any, Optional

from compression.data_types import (
    CompressedContext,
    Context,
    SelectionResult,
)


def build_llmlingua_compressor(
    model_id: str = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
    use_llmlingua2: bool = True,
    device_map: str = "auto",
) -> Any:
    """Construct a `llmlingua.PromptCompressor` instance.

    Imports lazily so importing `compression.llmlingua_baseline` doesn't pull
    `llmlingua` (and its model) unless the caller actually uses it.
    """
    from llmlingua import PromptCompressor
    return PromptCompressor(
        model_name=model_id,
        use_llmlingua2=use_llmlingua2,
        device_map=device_map,
    )


def llmlingua2_compress(
    compressor: Any,
    contexts: list[Context],
    question: str,
    budget_tokens: int,
    tokenizer,
    method_label: str = "llmlingua2",
) -> tuple[CompressedContext, SelectionResult]:
    """Compress the joined top-K context to roughly `budget_tokens` *generator-tokens*.

    LLMLingua-2 reports its own xlm-roberta-tokenized count; we re-tokenize the
    compressed output with the generator's tokenizer to keep the column
    `compressed_doc_token_count` apples-to-apples with the attention method.
    """
    # Rebuild the chunked text in the same shape the attention method consumes.
    chunk_blocks = []
    for c in contexts:
        title = c.title or "?"
        rank = c.rank if c.rank is not None else "?"
        chunk_blocks.append(
            f"[DOC {rank} | id={c.context_id} | title={title}]\n{c.text}"
        )
    joined = "\n\n".join(chunk_blocks)

    # Original generator-token count for the compression-ratio column.
    orig_doc_tokens = sum(
        len(tokenizer.encode(c.text, add_special_tokens=False)) for c in contexts
    )

    # LLMLingua-2 expects either `target_token` (absolute) or `rate` (fraction).
    # We use absolute; this controls the LLMLingua tokenizer's token count, not
    # the generator's, so the realized generator-token count may differ ±10%.
    result = compressor.compress_prompt(
        [joined],
        instruction=question,
        question="",  # LLMLingua-2's "question" field is for forced-keep; leave blank.
        target_token=int(budget_tokens),
        force_tokens=["\n", "?", "."],  # preserve sentence/paragraph structure
        drop_consecutive=True,
    )
    compressed_text = result.get("compressed_prompt") or ""

    # Re-tokenize with the generator's tokenizer for a fair comparison.
    compressed_doc_tokens = len(
        tokenizer.encode(compressed_text, add_special_tokens=False)
    )

    compressed = CompressedContext(
        text=compressed_text,
        chunks=[],
        original_doc_token_count=orig_doc_tokens,
        compressed_doc_token_count=compressed_doc_tokens,
        full_prompt_token_count=0,  # filled in by the orchestrator after generation
        dropped_chunks=[],
    )
    selection = SelectionResult(
        budget=int(budget_tokens),
        method=method_label,
        kept_token_indices=set(),
        dropped_token_indices=set(),
        kept_word_unit_ids=set(),
        dropped_word_unit_ids=set(),
        chunk_allocations={},
        chunk_realized_token_counts={},
        chunk_quota_slack={},
        chunk_scores={},
        dropped_chunks=[],
        retained_chunks=[c.context_id for c in contexts],
        diagnostics={
            "llmlingua_model": getattr(compressor, "model_name", None),
            "llmlingua_reported_origin_tokens": result.get("origin_tokens"),
            "llmlingua_reported_compressed_tokens": result.get("compressed_tokens"),
            "llmlingua_ratio": result.get("ratio"),
        },
    )
    return compressed, selection
