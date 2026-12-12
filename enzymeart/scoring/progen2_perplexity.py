from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Iterable, List, Mapping, MutableMapping

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.dynamic_module_utils import get_class_from_dynamic_module


DEFAULT_MODEL_NAME = os.environ.get("ENZYMEART_PROGEN2_MODEL", "hugohrban/progen2-small")


def _legacy_progen_model(model_path: str | Path, config, class_reference: str):
    model_class = get_class_from_dynamic_module(class_reference, model_path)

    class ProGenForScoring(model_class):
        @classmethod
        def can_generate(cls) -> bool:
            return False

        def __init__(self, config):
            super().__init__(config)
            self.post_init()
            if not hasattr(self.transformer, "get_head_mask"):
                self.transformer.get_head_mask = _unmasked_heads

    model = ProGenForScoring.from_pretrained(model_path, config=config)
    for block in model.transformer.h:
        attention = block.attn
        weight = attention.qkv_proj.weight
        attention.bias = torch.ones_like(attention.bias, device=weight.device).tril()
        attention.masked_bias = torch.tensor(-1e9, device=weight.device)
        del attention.scale_attn
        scale = weight.new_tensor(math.sqrt(attention.head_dim))
        attention.register_buffer("scale_attn", scale, persistent=False)
    return model


def _unmasked_heads(head_mask, num_layers: int):
    if head_mask is not None:
        raise ValueError("ProGen2 perplexity scoring does not accept a head mask.")
    return [None] * num_layers


def _load_model_and_tokenizer(model_name: str | Path | None = None):
    resolved = model_name or DEFAULT_MODEL_NAME
    config = AutoConfig.from_pretrained(resolved, trust_remote_code=True)
    class_reference = getattr(config, "auto_map", {}).get("AutoModelForCausalLM")
    if config.model_type == "progen" and class_reference:
        model = _legacy_progen_model(resolved, config, class_reference)
    else:
        model = AutoModelForCausalLM.from_pretrained(resolved, config=config, trust_remote_code=True)
    if Path(resolved).is_dir():
        tokenizer = Tokenizer.from_file(str(Path(resolved) / "tokenizer.json"))
    else:
        tokenizer = Tokenizer.from_pretrained(resolved)
    tokenizer.no_padding()
    return model, tokenizer


def _sequence_ppl(
    model,
    tokenizer: Tokenizer,
    sequence: str,
    *,
    device: torch.device | str,
) -> float | None:
    ids = tokenizer.encode(sequence).ids
    if len(ids) < 2:
        return None

    input_ids = torch.tensor(ids, device=device).unsqueeze(0)

    with torch.no_grad():
        logits = model(input_ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()

    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )
    return float(torch.exp(loss).item())


def predict_ppl(
    samples: Iterable[Mapping[str, str]],
    *,
    model_name: str | Path | None = None,
    device: torch.device | str | None = None,
) -> List[MutableMapping[str, float | None]]:
    """Return an id and ProGen2 ppl score for each sample containing a sequence.

    Missing IDs default to the zero-based input index. The score is None
    when the tokenizer produces fewer than two tokens.
    """
    model, tokenizer = _load_model_and_tokenizer(model_name)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    results = []
    for idx, sample in enumerate(samples):
        if "sequence" not in sample:
            raise ValueError(f"Sample {idx} is missing 'sequence'.")
        seq_id = sample.get("id", idx)
        ppl_val = _sequence_ppl(model, tokenizer, sample["sequence"], device=device)
        results.append({"id": seq_id, "ppl": ppl_val})
    return results


__all__ = ["predict_ppl", "DEFAULT_MODEL_NAME"]
