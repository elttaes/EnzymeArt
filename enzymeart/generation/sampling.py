import math

import torch


def _add_gumbel_noise(values, scale):
    uniform = torch.rand_like(values) + 1e-8
    gumbel = -torch.log(-torch.log(uniform) + 1e-8)
    return values + scale * gumbel


def mask_below_noisy_rank(scores, rank, noise_scale):
    """Mask values below the score at the given zero-based rank in each perturbed row."""
    scores = _add_gumbel_noise(scores, noise_scale)
    cutoff = scores.sort(dim=-1).values.gather(-1, rank)
    return scores < cutoff


def sample_gumbel(logits, noise_scale):
    """Return the selected token IDs and their log probabilities along the final axis."""
    scores, tokens = _add_gumbel_noise(logits, noise_scale).log_softmax(dim=-1).max(dim=-1)
    return tokens, scores


def filter_top_p(logits, top_p):
    """Keep the highest logits through the first token that exceeds the cumulative cutoff."""
    rows = logits.reshape(-1, logits.size(-1))
    ranked, order = rows.sort(dim=-1, descending=True)
    cumulative_probability = ranked.softmax(dim=-1).cumsum(dim=-1)
    above_threshold = cumulative_probability > top_p
    ranked[:, 1:].masked_fill_(above_threshold[:, :-1], -math.inf)
    return ranked.gather(-1, order.argsort(dim=-1)).reshape(logits.shape)


def repeated_token_positions(tokens, ratio):
    """Mark tokens whose frequency in their row is strictly greater than ratio."""
    if not tokens.numel():
        return torch.zeros_like(tokens, dtype=torch.bool)

    cutoff = tokens.size(1) * ratio
    repeated = []
    for row in tokens:
        _, token_indices, counts = torch.unique(row, return_inverse=True, return_counts=True)
        repeated.append(counts[token_indices].double() > cutoff)
    return torch.stack(repeated)
