"""Run forward passes with per-layer attention extraction and aggregation."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch

from compression.config import ScoringConfig
from compression.data_types import AttentionScoreResult, TokenizedPrompt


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

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )

        attentions = getattr(outputs, "attentions", None)
        if attentions is None:
            raise RuntimeError(
                "model returned no attentions. Verify attn_implementation=\"eager\" "
                "and that output_attentions=True is supported by the model."
            )

        query_idx = torch.tensor(prompt.query_positions, dtype=torch.long, device=device)
        doc_idx = torch.tensor(prompt.document_positions, dtype=torch.long, device=device)

        per_layer: list[torch.Tensor] = []
        usable_layers: list[int] = []
        skipped_layers: list[dict[str, Any]] = []
        target_dtype = torch.float32

        for layer_idx, attn in enumerate(attentions):
            try:
                if attn is None:
                    skipped_layers.append({
                        "index": layer_idx,
                        "reason": "attention_is_none",
                        "tensor_shape": None,
                    })
                    continue
                if not isinstance(attn, torch.Tensor):
                    skipped_layers.append({
                        "index": layer_idx,
                        "reason": "non_tensor",
                        "tensor_shape": str(type(attn)),
                    })
                    continue
                if attn.dim() != 4:
                    skipped_layers.append({
                        "index": layer_idx,
                        "reason": "non_4d_tensor",
                        "tensor_shape": tuple(attn.shape),
                    })
                    continue
                if attn.shape[-1] != input_ids.shape[-1] or attn.shape[-2] != input_ids.shape[-1]:
                    skipped_layers.append({
                        "index": layer_idx,
                        "reason": "shape_mismatch",
                        "tensor_shape": tuple(attn.shape),
                    })
                    continue
                a_qd = attn[0].index_select(1, query_idx).index_select(2, doc_idx)
                a_qd = a_qd.to(target_dtype)
                if not torch.isfinite(a_qd).all():
                    skipped_layers.append({
                        "index": layer_idx,
                        "reason": "non_finite_values",
                        "tensor_shape": tuple(attn.shape),
                    })
                    continue
                head_mean = a_qd.mean(dim=0)
                query_sum = head_mean.sum(dim=0)
                if self.config.attention_buffer_target == "cpu":
                    query_sum = query_sum.cpu()
                per_layer.append(query_sum)
                usable_layers.append(layer_idx)
            finally:
                if isinstance(attn, torch.Tensor):
                    del attn

        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        total_layers = len(attentions)
        if total_layers == 0:
            raise InsufficientLayersError("Model returned 0 attention layers.")
        usable_fraction = len(usable_layers) / total_layers
        if usable_fraction < self.config.min_usable_layer_fraction:
            raise InsufficientLayersError(
                f"Usable layer fraction {usable_fraction:.3f} below threshold "
                f"{self.config.min_usable_layer_fraction:.3f}. Skipped: {skipped_layers}."
            )

        per_layer_stack = torch.stack(per_layer, dim=0)
        doc_scores = per_layer_stack.mean(dim=0)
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

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map=config.device_map,
        attn_implementation=config.attn_implementation,
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def detect_qwen(model_id: str) -> bool:
    return "qwen" in model_id.lower()
