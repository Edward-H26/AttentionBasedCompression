"""Small utilities reused across the package, scripts, and notebooks.

Intentionally narrow scope: only helpers that are duplicated in 2+ places.
Importing this is cheap — no torch, no transformers, no model weights.

Public surface:
    File I/O:                    read_jsonl, write_jsonl, iter_jsonl
    Filesystem-safe model IDs:   safe_model_dir
    .env loading:                load_dotenv_into_environ, repo_root_from
    Model-family detection:      detect_qwen3_or_later
    Multimodal-config support:   resolve_num_hidden_layers
    Chat-template normalization: apply_chat_template_to_ids
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Union

PathLike = Union[str, Path]


# -- JSONL ---------------------------------------------------------------

def iter_jsonl(path: PathLike) -> Iterator[dict]:
    """Yield each non-empty JSON object from `path`, one per line."""
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def read_jsonl(path: PathLike) -> list[dict]:
    """Read a whole JSONL file into memory."""
    return list(iter_jsonl(path))


def write_jsonl(rows: Iterable[dict], path: PathLike, mode: str = "w") -> int:
    """Write rows to a JSONL file. Returns the number of rows written.

    `mode='w'` overwrites; `mode='a'` appends. Parent directories are created.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, mode, encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


# -- model id <-> dir name ----------------------------------------------

def safe_model_dir(model_id: str) -> str:
    """Sanitize a HF model ID for use as a filesystem path component.

    `meta-llama/Llama-3.1-8B-Instruct` → `meta-llama__Llama-3.1-8B-Instruct`
    """
    return model_id.replace("/", "__")


# -- env / .env --------------------------------------------------------

def repo_root_from(file_path: PathLike) -> Path:
    """Walk up from a script file to the directory containing the `compression`
    package (the canonical repo root). Falls back to the file's grandparent.
    """
    p = Path(file_path).resolve()
    for ancestor in (p, *p.parents):
        if (ancestor / "compression" / "__init__.py").exists():
            return ancestor
    return p.parent.parent


def load_dotenv_into_environ(repo_root: Optional[PathLike] = None) -> bool:
    """Load `.env` into `os.environ` if present and python-dotenv is installed.

    Sets `HF_TOKEN` from `HUGGINGFACE_TOKEN` if only the latter is present, so
    callers that look at either name see the token.

    Returns True if a `.env` was found and applied, False otherwise.
    """
    try:
        from dotenv import dotenv_values
    except ImportError:
        return False
    if repo_root is None:
        repo_root = repo_root_from(__file__)
    env_path = Path(repo_root) / ".env"
    if not env_path.exists():
        return False
    for k, v in dotenv_values(env_path).items():
        if v is not None and k not in os.environ:
            os.environ[k] = v
    if "HUGGINGFACE_TOKEN" in os.environ and "HF_TOKEN" not in os.environ:
        os.environ["HF_TOKEN"] = os.environ["HUGGINGFACE_TOKEN"]
    return True


# -- model-family detection --------------------------------------------------

def detect_qwen3_or_later(model_id: str) -> bool:
    """True when the model expects `enable_thinking=False` to suppress
    Qwen3+ "thinking" tokens. Safe to call with any model id; returns False
    for non-Qwen / older-Qwen families.

    Examples:
        Qwen/Qwen3.5-9B      -> True
        Qwen/Qwen3-7B        -> True
        Qwen/Qwen2.5-7B      -> False
        meta-llama/Llama-... -> False
    """
    mid = (model_id or "").lower()
    return "qwen3" in mid or "qwen-3" in mid


def resolve_num_hidden_layers(config: Any) -> int:
    """Resolve `num_hidden_layers` regardless of how the config nests it.

    Most causal LMs expose it at the top level. Multimodal models (e.g.
    Gemma-4 with `Gemma4Config`) nest the language config under
    `text_config` / `language_config` / `decoder_config`.
    """
    if hasattr(config, "num_hidden_layers"):
        return int(config.num_hidden_layers)
    for attr in ("text_config", "language_config", "decoder_config"):
        sub = getattr(config, attr, None)
        if sub is not None and hasattr(sub, "num_hidden_layers"):
            return int(sub.num_hidden_layers)
    raise AttributeError(
        f"Could not resolve num_hidden_layers from {type(config).__name__}"
    )


# -- chat-template normalization --------------------------------------------

def apply_chat_template_to_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
    extra_kwargs: Optional[dict[str, Any]] = None,
) -> list[int]:
    """Call `tokenizer.apply_chat_template(..., tokenize=True)` and return a
    flat list of token ids regardless of transformers version.

    transformers 5.x returns a `BatchEncoding` from this call; 4.x returns a
    list[int]. Some tokenizers also produce a `torch.Tensor` or a nested list
    when `return_tensors` is passed. This helper normalizes all of those into
    a Python list[int] so the rest of the pipeline can iterate token ids
    uniformly.

    Used by `token_mapping`, `generation`, `inference_api` to avoid each
    re-implementing the same try/isinstance dance.
    """
    extra = extra_kwargs or {}
    try:
        out = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            **extra,
        )
    except TypeError:
        out = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
        )
    # BatchEncoding (transformers 5.x) — dict-like with input_ids
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    elif isinstance(out, dict) and "input_ids" in out:
        out = out["input_ids"]
    # torch.Tensor — only imported if needed (kept utils light)
    try:
        import torch as _torch  # local import; no eager dep
        if isinstance(out, _torch.Tensor):
            out = out.tolist()
    except ImportError:
        pass
    # Nested list ([[ids]]) — flatten one level
    if out and isinstance(out, list) and isinstance(out[0], list):
        out = out[0]
    return list(out)
