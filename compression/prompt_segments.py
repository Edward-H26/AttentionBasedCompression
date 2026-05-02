"""Build typed prompt segments for scoring and generation."""

from __future__ import annotations

from compression.data_types import Context, PromptSegment, RAGExample

INSTRUCTION = (
    "You are a helpful assistant. Give a single, concise answer to the question "
    "using the provided contexts.\nIf the provided contexts are not sufficient, "
    "you may also use your own knowledge."
)

INSTRUCTION_RANKIFY = (
    "You are a helpful assistant. Give a single, concise answer to the question "
    "using the provided contexts.\nIf the provided contexts are not sufficient, "
    "you may also use your own knowledge"
)


def format_chunk_metadata(chunk: Context) -> str:
    rank = chunk.rank if chunk.rank is not None else "?"
    title = chunk.title if chunk.title else "?"
    return f"[DOC {rank} | id={chunk.context_id} | title={title}]"


def build_scoring_segments(example: RAGExample, contexts: list[Context]) -> list[PromptSegment]:
    """Build the causally-valid scoring prompt: Contexts -> Question -> Answer.

    Order matters: in a decoder-only causal LM, query tokens cannot attend to
    future positions, so document tokens must precede the literal question.
    """
    segments: list[PromptSegment] = []
    segments.append(PromptSegment(role="instruction", text=INSTRUCTION + "\n"))
    segments.append(PromptSegment(role="context_label", text="Contexts:\n"))

    for chunk in contexts:
        header = format_chunk_metadata(chunk)
        segments.append(PromptSegment(
            role="metadata",
            text=header + "\n",
            chunk_id=chunk.context_id,
            chunk_rank=chunk.rank,
        ))
        segments.append(PromptSegment(
            role="document",
            text=chunk.text,
            chunk_id=chunk.context_id,
            chunk_rank=chunk.rank,
        ))
        segments.append(PromptSegment(
            role="separator",
            text="\n\n",
            chunk_id=chunk.context_id,
            chunk_rank=chunk.rank,
        ))

    segments.append(PromptSegment(role="question_label", text="Question: "))
    segments.append(PromptSegment(role="query", text=example.question))
    segments.append(PromptSegment(role="separator", text="\n"))
    segments.append(PromptSegment(role="answer_label", text="Answer:"))
    return segments


def build_generation_prompt(question: str, compressed_context: str) -> str:
    """Build the rankify_compat generation prompt verbatim (typo preserved)."""
    return (
        f"{INSTRUCTION_RANKIFY} Question: {question}\n"
        f"Contexts:\n{compressed_context}\n"
        f"Answer:"
    )


def assemble_segment_text(segments: list[PromptSegment]) -> str:
    return "".join(seg.text for seg in segments)
