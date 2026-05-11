"""Optional generation backend that calls the HuggingFace Inference Providers API.

Use this when GPU memory is too small to host the generation model locally,
or when comparing answers across many large models without downloading any.

Note: HF Inference does NOT expose attention weights. The attention-scoring
step in this repo therefore must still run locally on a smaller open model.
This module covers ONLY generation.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Optional

from huggingface_hub import InferenceClient

from compression.config import GenerationConfig
from compression.generation import strip_think_tags
from compression.prompt_segments import build_generation_prompt


@dataclass
class HFInferenceGenerator:
    model_id: str
    api_key: str
    timeout: int = 60
    retries: int = 3

    def __post_init__(self) -> None:
        self._client = InferenceClient(api_key=self.api_key, timeout=self.timeout)

    def generate(
        self,
        question: str,
        compressed_context: str,
        config: GenerationConfig,
        tokenizer=None,
    ) -> tuple[str, str, int]:
        """Return (prediction, raw_prompt, full_prompt_token_count).

        full_prompt_token_count is computed locally with `tokenizer` if provided
        (so it stays comparable across local + API runs), else 0.
        """
        raw_prompt = build_generation_prompt(question, compressed_context)
        # Disable Qwen3+ "thinking" mode at the server-side chat-template stage
        # so the generator emits a final answer directly instead of burning the
        # token budget on a <think>...</think> block.
        extra_body: dict[str, Any] = {}
        mid = self.model_id.lower()
        if "qwen3" in mid or "qwen3.5" in mid or "qwen-3" in mid:
            extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        last_err: Optional[Exception] = None
        for attempt in range(self.retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": raw_prompt}],
                    max_tokens=config.max_new_tokens,
                    temperature=0.0 if not config.do_sample else 0.7,
                    extra_body=extra_body or None,
                )
                text = resp.choices[0].message.content or ""
                if config.strip_qwen_think_tags:
                    text, _ = strip_think_tags(text)
                else:
                    text = text.strip()
                full_prompt_tokens = 0
                if tokenizer is not None:
                    try:
                        out = tokenizer.apply_chat_template(
                            [{"role": "user", "content": raw_prompt}],
                            tokenize=True,
                            add_generation_prompt=True,
                        )
                        if hasattr(out, "input_ids") or (isinstance(out, dict) and "input_ids" in out):
                            out = out["input_ids"]
                        full_prompt_tokens = len(out)
                    except Exception:
                        full_prompt_tokens = len(tokenizer.encode(raw_prompt, add_special_tokens=True))
                return text, raw_prompt, full_prompt_tokens
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.retries - 1:
                    time.sleep(2 ** attempt)
        raise RuntimeError(f"HF Inference API failed after {self.retries} attempts: {last_err}")


def load_hf_token_from_env() -> Optional[str]:
    """Read HUGGINGFACE_TOKEN (or HF_TOKEN) from process env or repo .env file."""
    tok = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    if tok:
        return tok
    # Fall through: load .env if dotenv is available, then re-check env.
    try:
        from compression.utils import load_dotenv_into_environ
        load_dotenv_into_environ()
    except Exception:  # noqa: BLE001  -- best-effort
        return None
    return os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
