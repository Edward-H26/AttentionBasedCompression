"""Run answer generation with deterministic settings on the rankify_compat prompt."""

from __future__ import annotations

import re
from typing import Any, Optional

import torch

from compression.config import GenerationConfig
from compression.prompt_segments import build_generation_prompt

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def strip_think_tags(text: str) -> tuple[str, int]:
    """Strip <think>...</think> blocks from output. Returns (clean_text, num_blocks_stripped)."""
    matches = THINK_BLOCK_RE.findall(text)
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    return cleaned, len(matches)


def build_chat_generation_input(
    tokenizer,
    question: str,
    compressed_context: str,
    use_chat_template: bool,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[torch.Tensor, str]:
    raw_prompt = build_generation_prompt(question, compressed_context)
    chat_template_kwargs = chat_template_kwargs or {}
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [{"role": "user", "content": raw_prompt}]
        try:
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                **chat_template_kwargs,
            )
        except TypeError:
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
    else:
        ids = tokenizer.encode(raw_prompt, return_tensors="pt", add_special_tokens=True)
    if hasattr(ids, "input_ids") or (isinstance(ids, dict) and "input_ids" in ids):
        ids = ids["input_ids"]
    if isinstance(ids, list):
        ids = torch.tensor([ids], dtype=torch.long) if ids and not isinstance(ids[0], list) else torch.tensor(ids, dtype=torch.long)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    return ids, raw_prompt


@torch.no_grad()
def run_generation(
    model: torch.nn.Module,
    tokenizer,
    question: str,
    compressed_context: str,
    config: GenerationConfig,
    use_chat_template: bool = True,
    chat_template_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[str, str, int]:
    """Generate an answer.

    Returns (prediction, raw_prompt, full_prompt_token_count).
    """
    input_ids, raw_prompt = build_chat_generation_input(
        tokenizer=tokenizer,
        question=question,
        compressed_context=compressed_context,
        use_chat_template=use_chat_template,
        chat_template_kwargs=chat_template_kwargs,
    )
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = torch.ones_like(input_ids)

    full_prompt_token_count = int(input_ids.shape[-1])

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.do_sample,
        "num_beams": config.num_beams,
        "use_cache": True,
    }
    if config.do_sample is False:
        gen_kwargs.pop("temperature", None)
    if tokenizer.pad_token_id is not None:
        gen_kwargs["pad_token_id"] = tokenizer.pad_token_id
    elif tokenizer.eos_token_id is not None:
        gen_kwargs["pad_token_id"] = tokenizer.eos_token_id

    out_ids = model.generate(**gen_kwargs)
    new_token_ids = out_ids[0, input_ids.shape[-1]:].tolist()
    raw_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
    if config.strip_qwen_think_tags:
        cleaned, _ = strip_think_tags(raw_text)
    else:
        cleaned = raw_text.strip()
    return cleaned, raw_prompt, full_prompt_token_count
