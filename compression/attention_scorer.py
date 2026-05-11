"""Run forward passes with per-layer attention extraction and aggregation."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch

from compression.config import ScoringConfig
from compression.data_types import AttentionScoreResult, TokenizedPrompt
from compression.utils import (
    detect_qwen3_or_later as detect_qwen,  # backward-compat alias
    resolve_num_hidden_layers as _resolve_num_hidden_layers,
)


class InsufficientLayersError(RuntimeError):
    pass


class AttentionScorer:
    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        config: ScoringConfig,
        model_id: str,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.model_id = model_id

    @torch.no_grad()
    def score(self, prompt: TokenizedPrompt) -> AttentionScoreResult:
        if not prompt.query_positions:
            raise ValueError("Empty query_positions; cannot score.")
        if not prompt.document_positions:
            raise ValueError("Empty document_positions; cannot score.")

        device = next(self.model.parameters()).device
        input_ids = prompt.input_ids.to(device)
        attention_mask = prompt.attention_mask.to(device)
        seq_len = int(input_ids.shape[-1])

        query_idx = torch.tensor(prompt.query_positions, dtype=torch.long, device=device)
        doc_idx = torch.tensor(prompt.document_positions, dtype=torch.long, device=device)

        per_layer: dict[int, torch.Tensor] = {}
        skipped_layers: list[dict[str, Any]] = []
        target_dtype = torch.float32
        head_mode = (self.config.head_aggregation or "mean").lower()
        q_mode = (self.config.query_aggregation or "sum").lower()
        head_top_k = int(self.config.head_top_k or 1)
        offload_cpu = self.config.attention_buffer_target == "cpu"

        def _reduce(attn: torch.Tensor, layer_idx: int) -> torch.Tensor | None:
            """Per-layer reduction: [1, H, S, S] → [|D|]. Returns None if layer is unusable."""
            if attn is None or not isinstance(attn, torch.Tensor):
                skipped_layers.append({"index": layer_idx, "reason": "attention_is_none_or_non_tensor", "tensor_shape": None})
                return None
            if attn.dim() != 4 or attn.shape[-1] != seq_len or attn.shape[-2] != seq_len:
                skipped_layers.append({"index": layer_idx, "reason": "shape_mismatch", "tensor_shape": tuple(attn.shape)})
                return None
            a_qd = attn[0].index_select(1, query_idx).index_select(2, doc_idx).to(target_dtype)
            if not torch.isfinite(a_qd).all():
                skipped_layers.append({"index": layer_idx, "reason": "non_finite_values", "tensor_shape": tuple(attn.shape)})
                return None
            if head_mode == "max":
                head_reduced = a_qd.max(dim=0).values
            elif head_mode == "top_k_mean":
                k = max(1, min(head_top_k, a_qd.shape[0]))
                head_reduced = torch.topk(a_qd, k=k, dim=0).values.mean(dim=0)
            else:
                head_reduced = a_qd.mean(dim=0)
            if q_mode == "mean":
                qr = head_reduced.mean(dim=0)
            elif q_mode == "max":
                qr = head_reduced.max(dim=0).values
            else:
                qr = head_reduced.sum(dim=0)
            return qr.cpu() if offload_cpu else qr

        # ── Streaming hook path: register on each self_attn submodule.
        # The hook intercepts the layer's output tuple, reduces attn_weights
        # to [|D|], stores it, then returns the tuple with attn_weights set
        # to None so transformers does NOT accumulate the full attentions
        # tensor list in GPU memory. This is the V1-SPEC "per-layer hook"
        # pattern and avoids OOM on long-passage scoring prompts.
        #
        # Different model families nest the decoder layers differently:
        #   - Llama, Qwen2/3:           model.model.layers
        #   - Multimodal (e.g. Gemma4): model.model.language_model.layers
        #   - Older variants:           model.language_model.model.layers
        # We try the candidates in order.
        attn_modules: list[Any] = []
        candidate_paths = [
            ("model", "model", "layers"),
            ("model", "model", "language_model", "layers"),
            ("model", "language_model", "model", "layers"),
            ("model", "text_model", "layers"),
        ]
        for path in candidate_paths:
            try:
                obj: Any = self
                for attr in path:
                    obj = getattr(obj, attr)
                attn_modules = [layer.self_attn for layer in obj]
                if attn_modules:
                    break
            except (AttributeError, TypeError):
                continue

        def _make_hook(idx: int):
            def _hook(module, inputs, outputs):
                # outputs is typically (attn_output, attn_weights, *rest) in eager attention
                if not isinstance(outputs, tuple) or len(outputs) < 2:
                    return outputs
                attn_w = outputs[1]
                reduced = _reduce(attn_w, idx)
                if reduced is not None:
                    per_layer[idx] = reduced
                # Replace attn_weights with None so the outer loop doesn't keep it on GPU.
                if attn_w is not None:
                    del attn_w
                new_out = list(outputs)
                new_out[1] = None
                return tuple(new_out)
            return _hook

        hooks = [m.register_forward_hook(_make_hook(i)) for i, m in enumerate(attn_modules)]

        try:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
            # Per-layer reduction already happened inside the hooks. We don't need
            # to inspect outputs.attentions (which is now a tuple of Nones / dropped).
            attentions_len = (
                len(hooks) if hooks else _resolve_num_hidden_layers(self.model.config)
            )
            del outputs
        finally:
            for h in hooks:
                h.remove()

        # Fallback: if the streaming hooks didn't capture anything (e.g. unusual
        # model architecture without `model.layers`), fall back to the legacy
        # tuple-iteration path.
        if not per_layer:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
            attentions = getattr(outputs, "attentions", None)
            del outputs
            if attentions is None:
                raise RuntimeError(
                    "model returned no attentions. Verify attn_implementation=\"eager\".")
            attentions_len = len(attentions)
            for layer_idx, attn in enumerate(attentions):
                reduced = _reduce(attn, layer_idx)
                if reduced is not None:
                    per_layer[layer_idx] = reduced
                if isinstance(attn, torch.Tensor):
                    del attn
            del attentions

        usable_layers = sorted(per_layer.keys())

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        total_layers = int(attentions_len) if attentions_len else _resolve_num_hidden_layers(self.model.config)
        if total_layers == 0:
            raise InsufficientLayersError("Model returned 0 attention layers.")
        usable_fraction = len(usable_layers) / total_layers
        if usable_fraction < self.config.min_usable_layer_fraction:
            raise InsufficientLayersError(
                f"Usable layer fraction {usable_fraction:.3f} below threshold "
                f"{self.config.min_usable_layer_fraction:.3f}. Skipped: {skipped_layers}."
            )

        # per_layer is a dict (from streaming hooks); stack in layer order.
        per_layer_stack = torch.stack([per_layer[i] for i in usable_layers], dim=0)

        # Layer-subset filter: optionally use only the late or early half of usable
        # layers. "Retrieval heads" research suggests late layers carry the
        # query→context retrieval signal more strongly than early layers.
        layer_subset = (self.config.layer_subset or "all").lower()
        n_layers = per_layer_stack.shape[0]
        if layer_subset == "late_half" and n_layers >= 2:
            half = n_layers // 2
            subset_stack = per_layer_stack[half:]
        elif layer_subset == "early_half" and n_layers >= 2:
            half = n_layers // 2
            subset_stack = per_layer_stack[:half]
        else:
            subset_stack = per_layer_stack

        layer_mode = (self.config.layer_aggregation or "mean").lower()
        if layer_mode == "mean":
            doc_scores = subset_stack.mean(dim=0)
        elif layer_mode == "max":
            doc_scores = subset_stack.max(dim=0).values
        else:
            doc_scores = subset_stack.mean(dim=0)
        if not torch.isfinite(doc_scores).all():
            raise RuntimeError("Aggregated doc_scores contain non-finite values.")

        query_tokens = [
            prompt.token_records[i].token_text for i in prompt.query_positions
        ]
        document_tokens = [
            prompt.token_records[i].token_text for i in prompt.document_positions
        ]

        return AttentionScoreResult(
            doc_scores=doc_scores.cpu(),
            per_layer_doc_scores=per_layer_stack.cpu(),
            usable_layers=usable_layers,
            skipped_layers=skipped_layers,
            query_tokens=query_tokens,
            document_tokens=document_tokens,
            diagnostics={
                "total_layers": total_layers,
                "usable_layers_count": len(usable_layers),
                "usable_layer_fraction": usable_fraction,
                "num_query_tokens": len(prompt.query_positions),
                "num_document_tokens": len(prompt.document_positions),
                "num_sink_excluded": len(prompt.sink_excluded_positions),
            },
        )


def load_model_and_tokenizer(
    model_id: str,
    config: ScoringConfig,
) -> tuple[torch.nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(config.dtype, torch.bfloat16)

    # transformers 5.x renamed `torch_dtype` to `dtype`. Try the new name first,
    # fall back to the legacy kwarg for older installations.
    common = dict(
        device_map=config.device_map,
        attn_implementation=config.attn_implementation,
        trust_remote_code=True,
    )
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype, **common)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, **common)
    model.eval()
    return model, tokenizer


# `detect_qwen` is re-exported from compression.utils.detect_qwen3_or_later
# at the top of this module so existing callers (compression.orchestrator)
# continue to work without changes.
