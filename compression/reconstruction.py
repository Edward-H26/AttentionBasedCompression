"""Reconstruct compressed context text from kept word units."""

from __future__ import annotations

from compression.data_types import (
    CompressedChunk,
    CompressedContext,
    Context,
    SelectionResult,
    TokenRecord,
)
from compression.prompt_segments import format_chunk_metadata


def reconstruct_context(
    tokenizer,
    contexts: list[Context],
    token_records: list[TokenRecord],
    selection: SelectionResult,
) -> CompressedContext:
    contexts_by_id = {c.context_id: c for c in contexts}
    by_chunk: dict[str, list[TokenRecord]] = {}
    original_doc_token_count = 0
    for rec in token_records:
        if rec.role == "document" and rec.chunk_id is not None:
            by_chunk.setdefault(rec.chunk_id, []).append(rec)
            original_doc_token_count += 1

    compressed_chunks: list[CompressedChunk] = []
    chunks_text_parts: list[str] = []
    compressed_doc_token_count = 0

    chunk_order = sorted(
        by_chunk.keys(),
        key=lambda cid: contexts_by_id[cid].rank if cid in contexts_by_id and contexts_by_id[cid].rank is not None else 0,
    )

    for chunk_id in chunk_order:
        if chunk_id in selection.dropped_chunks:
            continue
        chunk = contexts_by_id.get(chunk_id)
        if chunk is None:
            continue
        chunk_records = by_chunk[chunk_id]
        kept_records = [
            r for r in chunk_records
            if (not r.sink_excluded and r.global_token_index in selection.kept_token_indices)
            or (r.sink_excluded)
        ]
        kept_token_ids = [r.token_id for r in kept_records]
        if not kept_token_ids:
            continue
        try:
            decoded = tokenizer.decode(
                kept_token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        except Exception:
            decoded = " ".join(r.token_text for r in kept_records)
        decoded = decoded.lstrip()

        header = format_chunk_metadata(chunk)
        compressed_chunks.append(CompressedChunk(
            chunk_id=chunk_id,
            chunk_rank=chunk.rank or 0,
            metadata_header=header,
            compressed_text=decoded,
            original_token_count=len(chunk_records),
            compressed_token_count=len([
                r for r in chunk_records
                if not r.sink_excluded and r.global_token_index in selection.kept_token_indices
            ]),
        ))
        compressed_doc_token_count += len([
            r for r in chunk_records
            if not r.sink_excluded and r.global_token_index in selection.kept_token_indices
        ])
        chunks_text_parts.append(f"{header}\n{decoded}")

    text = "\n\n".join(chunks_text_parts)

    return CompressedContext(
        text=text,
        chunks=compressed_chunks,
        original_doc_token_count=original_doc_token_count,
        compressed_doc_token_count=compressed_doc_token_count,
        full_prompt_token_count=0,
        dropped_chunks=list(selection.dropped_chunks),
    )


def measure_full_prompt_tokens(tokenizer, prompt: str) -> int:
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    return len(ids)
