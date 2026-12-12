from __future__ import annotations

from typing import List, Sequence

import torch

from ..config import MASK_RATIO


def mask_sequence(seq, tokenizer, mlm_model, mask_ratio=MASK_RATIO, device=None):
    """Replace low-confidence residues with the tokenizer's mask token.

    The sequence must contain 1 to 1,000 residues. At least one valid
    position is masked, even when mask_ratio is zero.
    """
    if not seq:
        raise ValueError("Input sequence must not be empty.")
    if len(seq) > 1000:
        raise ValueError("Sequences longer than 1000 residues are not supported.")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlm_model = mlm_model.to(device).eval()

    mask_token_id = tokenizer.mask_token_id
    mask_token = tokenizer.mask_token
    if mask_token_id is None and mask_token is not None:
        mask_token_id = tokenizer.convert_tokens_to_ids(mask_token)
    if mask_token_id is None:
        raise ValueError("Tokenizer does not define a mask token.")

    seq_tokens = tokenizer([seq], padding=True, return_tensors="pt")

    seq_input_ids = seq_tokens['input_ids'].to(device)
    attention_mask = seq_tokens.get('attention_mask', torch.ones_like(seq_input_ids)).to(device)

    with torch.no_grad():
        logits = mlm_model(input_ids=seq_input_ids, attention_mask=attention_mask).logits
        probs = logits.softmax(dim=-1)
        max_probs, _ = probs.max(dim=-1)

    special_ids = set(tokenizer.all_special_ids or [])
    valid_positions = []
    seq_len = seq_input_ids.size(1)
    for pos in range(seq_len):
        if attention_mask[0, pos].item() == 0:
            continue
        token_id = seq_input_ids[0, pos].item()
        if token_id in special_ids:
            continue
        valid_positions.append(pos)

    if not valid_positions:
        raise ValueError("No valid positions available for masking.")

    num_to_mask = max(1, int(len(valid_positions) * mask_ratio))
    valid_tensor = torch.tensor(valid_positions, device=max_probs.device, dtype=torch.long)
    confidences = max_probs[0].index_select(0, valid_tensor)
    _, idxs = torch.topk(-confidences, k=num_to_mask)

    mask_symbol = mask_token or '[MASK]'
    mask_residue_set = set(idxs.tolist())
    masked_sequence = ''.join(
        mask_symbol if idx in mask_residue_set else aa
        for idx, aa in enumerate(seq)
    )
    return masked_sequence


def _pseudo_perplexity(
    model,
    tokenizer,
    sequences: Sequence[str],
    *,
    device: torch.device | str,
    mask_tokens: bool = False,
) -> List[float]:
    """Return one score per sequence, excluding padding from the mean log probability."""
    enc = tokenizer(list(sequences), padding=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    bsz, seq_len = input_ids.shape
    log_probs = torch.zeros(bsz, seq_len, device=device)

    with torch.no_grad():
        if mask_tokens:
            mask_token_id = tokenizer.mask_token_id
            if mask_token_id is None:
                raise ValueError("Tokenizer has no mask token id")

            for pos in range(seq_len):
                masked_input = input_ids.clone()
                masked_input[:, pos] = mask_token_id
                outputs = model(
                    input_ids=masked_input,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits
                true_token_ids = input_ids[:, pos]
                token_logits = logits[:, pos, :]
                token_log_probs = torch.log_softmax(token_logits, dim=-1)
                log_probs[:, pos] = token_log_probs.gather(1, true_token_ids.unsqueeze(1)).squeeze(1)
        else:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            token_log_probs = torch.log_softmax(logits, dim=-1)
            log_probs = token_log_probs.gather(2, input_ids.unsqueeze(2)).squeeze(2)

    if attention_mask is not None:
        mask = attention_mask.bool()
    else:
        mask = (
            input_ids != tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else torch.ones_like(input_ids, dtype=torch.bool)
        )

    seq_log_prob = (log_probs * mask).sum(dim=1)
    token_counts = mask.sum(dim=1)
    pppl = torch.exp(-seq_log_prob / token_counts)
    return pppl.cpu().tolist()


def batch_pseudo_perplexity(
    model,
    tokenizer,
    sequences: Sequence[str],
    *,
    batch_size: int = 256,
    device: torch.device | str | None = None,
    mask_tokens: bool = False,
) -> List[float]:
    """Score sequences in batches with a loaded model and preserve input order."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    scores: List[float] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        scores.extend(
            _pseudo_perplexity(
                model,
                tokenizer,
                batch,
                device=device,
                mask_tokens=mask_tokens,
            )
        )
    return scores
