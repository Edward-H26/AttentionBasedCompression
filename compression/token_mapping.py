"""Tokenize prompts with explicit role/span tracking."""

from __future__ import annotations

from typing import Any, Optional

import torch

from compression.config import SinkExclusionConfig
from compression.data_types import PromptSegment, TokenizedPrompt, TokenRecord


def _is_word_start_token(token_text: str) -> bool:
    """Heuristic for whether a BPE token begins a new word.

    Llama-3 tokenizer surfaces word-initial tokens with a leading space character
    in their decoded form; mid-word continuations have no leading space.
    Some BPE backends use 'Ġ' or '▁' as the leading-space marker. We accept
    any of: leading space, leading 'Ġ', leading '▁'.
    """
    if not token_text:
        return False
    if token_text[0] in (" ", " "):
        return True
    if token_text.startswith("Ġ"):
        return True
    if token_text.startswith("▁"):
        return True
    return False


def _decode_token_safe(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    except Exception:
        return tokenizer.convert_ids_to_tokens(token_id) or ""


def _is_sink_excluded(
    role: str,
    chunk_local_index: Optional[int],
    is_first_doc_after_metadata: bool,
    sink_cfg: SinkExclusionConfig,
) -> bool:
    if role == "special":
        return sink_cfg.exclude_bos
    if role != "document":
        return False
    if chunk_local_index is not None and chunk_local_index < sink_cfg.exclude_first_n_per_chunk:
        return True
    if is_first_doc_after_metadata and sink_cfg.exclude_metadata_adjacent:
        return True
    return False


def tokenize_segments(
    tokenizer,
    segments: list[PromptSegment],
    sink_cfg: SinkExclusionConfig,
    use_chat_template: bool = True,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
    device: Optional[str | torch.device] = None,
) -> TokenizedPrompt:
    """Tokenize segments individually, then optionally wrap with the chat template.

    Returns a TokenizedPrompt with one TokenRecord per final input token, including
    any chat-template wrapper tokens (tagged as role="special").
    """
    chat_template_kwargs = chat_template_kwargs or {}

    segment_token_ids: list[list[int]] = []
    segment_token_texts: list[list[str]] = []
    for seg in segments:
        ids = tokenizer.encode(seg.text, add_special_tokens=False)
        texts = [_decode_token_safe(tokenizer, t) for t in ids]
        segment_token_ids.append(ids)
        segment_token_texts.append(texts)

    body_token_ids: list[int] = []
    body_records: list[TokenRecord] = []
    chunk_local_counter: dict[str, int] = {}
    last_role_per_chunk: dict[str, str] = {}

    for seg, ids, texts in zip(segments, segment_token_ids, segment_token_texts):
        for token_id, token_text in zip(ids, texts):
            chunk_id = seg.chunk_id
            chunk_local_index: Optional[int] = None
            is_first_doc_after_metadata = False

            if seg.role == "document" and chunk_id is not None:
                chunk_local_index = chunk_local_counter.get(chunk_id, 0)
                chunk_local_counter[chunk_id] = chunk_local_index + 1
                is_first_doc_after_metadata = chunk_local_index == 0 and last_role_per_chunk.get(chunk_id) == "metadata"

            if chunk_id is not None:
                last_role_per_chunk[chunk_id] = seg.role

            global_index = len(body_records)
            body_token_ids.append(token_id)
            body_records.append(TokenRecord(
                global_token_index=global_index,
                token_id=token_id,
                token_text=token_text,
                role=seg.role,
                chunk_id=chunk_id,
                chunk_rank=seg.chunk_rank,
                chunk_local_token_index=chunk_local_index,
                sink_excluded=False,
                is_word_start=_is_word_start_token(token_text),
            ))

    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        body_text = "".join(seg.text for seg in segments)
        messages = [{"role": "user", "content": body_text}]
        try:
            wrapped_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                **chat_template_kwargs,
            )
        except TypeError:
            wrapped_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        if isinstance(wrapped_ids, torch.Tensor):
            wrapped_ids = wrapped_ids.tolist()
            if wrapped_ids and isinstance(wrapped_ids[0], list):
                wrapped_ids = wrapped_ids[0]

        body_set = set()
        body_remaining = list(body_token_ids)
        body_iter_idx = 0
        final_records: list[TokenRecord] = []

        for tid in wrapped_ids:
            if body_iter_idx < len(body_remaining) and tid == body_remaining[body_iter_idx]:
                rec = body_records[body_iter_idx]
                rec.global_token_index = len(final_records)
                final_records.append(rec)
                body_iter_idx += 1
            else:
                final_records.append(TokenRecord(
                    global_token_index=len(final_records),
                    token_id=tid,
                    token_text=_decode_token_safe(tokenizer, tid),
                    role="special",
                    is_word_start=False,
                ))
        if body_iter_idx < len(body_remaining):
            for offset in range(body_iter_idx, len(body_remaining)):
                rec = body_records[offset]
                rec.global_token_index = len(final_records)
                final_records.append(rec)
        token_records = final_records
        final_input_ids = [r.token_id for r in token_records]
    else:
        token_records = body_records
        final_input_ids = body_token_ids

    query_positions: list[int] = []
    document_positions: list[int] = []
    sink_excluded_positions: list[int] = []
    doc_position_to_chunk: dict[int, str] = {}

    for rec in token_records:
        is_first_doc_after_metadata = (
            rec.role == "document"
            and rec.chunk_local_token_index == 0
        )
        sink = _is_sink_excluded(
            role=rec.role,
            chunk_local_index=rec.chunk_local_token_index,
            is_first_doc_after_metadata=is_first_doc_after_metadata,
            sink_cfg=sink_cfg,
        )
        rec.sink_excluded = sink

        if rec.role == "query":
            query_positions.append(rec.global_token_index)
        elif rec.role == "document":
            if sink:
                sink_excluded_positions.append(rec.global_token_index)
            else:
                document_positions.append(rec.global_token_index)
                if rec.chunk_id is not None:
                    doc_position_to_chunk[rec.global_token_index] = rec.chunk_id
        elif rec.role == "special" and sink:
            sink_excluded_positions.append(rec.global_token_index)

    input_ids = torch.tensor([final_input_ids], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    if device is not None:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

    return TokenizedPrompt(
        input_ids=input_ids,
        attention_mask=attention_mask,
        token_records=token_records,
        query_positions=query_positions,
        document_positions=document_positions,
        sink_excluded_positions=sink_excluded_positions,
        doc_position_to_chunk=doc_position_to_chunk,
        metadata={"used_chat_template": use_chat_template},
    )


def validate_causal_order(prompt: TokenizedPrompt) -> None:
    if not prompt.query_positions:
        raise ValueError("No query positions found in scoring prompt.")
    if not prompt.document_positions:
        raise ValueError("No document positions found in scoring prompt.")
    min_q = min(prompt.query_positions)
    max_d = max(prompt.document_positions)
    if min_q <= max_d:
        raise ValueError(
            "Invalid scoring prompt order: literal query tokens must appear after "
            f"document tokens for query-to-document attention in a causal LM. "
            f"min(query_positions)={min_q}, max(document_positions)={max_d}."
        )


def query_question_standalone(tokenizer, question: str) -> list[int]:
    """Return the standalone tokenization of the question for query identity checks."""
    return tokenizer.encode(question, add_special_tokens=False)
