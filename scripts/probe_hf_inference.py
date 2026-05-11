"""Probe which HuggingFace Inference Provider chat-completion models respond to your token.

Reads HUGGINGFACE_TOKEN from environment or .env and tries a one-shot chat call against
each model in MODELS. Prints OK/FAIL with the upstream error (if any).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from compression.utils import load_dotenv_into_environ
load_dotenv_into_environ(REPO_ROOT)

from huggingface_hub import InferenceClient


MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen3.5-9B",
    "Qwen/Qwen3.5-27B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen2.5-7B-Instruct",
    "google/gemma-4-26B-A4B-it",
    "google/gemma-4-31B-it",
    "google/gemma-4-E4B-it",
    "google/gemma-4-E2B-it",
    "google/gemma-2-9b-it",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
]


def main() -> int:
    tok = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_TOKEN")
    if not tok:
        print("error: no HUGGINGFACE_TOKEN found (set env or fill .env)", file=sys.stderr)
        return 2
    client = InferenceClient(api_key=tok, timeout=60)
    ok, fail = 0, 0
    for m in MODELS:
        try:
            r = client.chat.completions.create(
                model=m,
                messages=[{"role": "user", "content": "Say OK."}],
                max_tokens=16,
                temperature=0.0,
            )
            text = (r.choices[0].message.content or "").strip()[:60]
            print(f"OK   {m:<45} -> {text!r}")
            ok += 1
        except Exception as exc:  # noqa: BLE001
            msg = str(exc).split("\n")[0][:120]
            print(f"FAIL {m:<45} -> {msg}")
            fail += 1
    print()
    print(f"{ok}/{ok+fail} models reachable")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
