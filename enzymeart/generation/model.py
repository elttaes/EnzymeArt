import math
from typing import Optional, Union

import torch
from torch import Tensor, nn
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForMaskedLM

from . import sampling
from .esm_backbone import EsmForEnzymeArt


_DEFAULT_SEQUENCE_MODEL = "facebook/esm2_t30_150M_UR50D"
_DEFAULT_TEXT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"


class DiffusionProteinLanguageModel(nn.Module):
    def __init__(self, sequence_model: EsmForEnzymeArt, text_model: nn.Module):
        super().__init__()
        self.net = sequence_model
        self.opt = text_model
        self.tokenizer = sequence_model.tokenizer
        self.mask_id = sequence_model.mask_id
        self.pad_id = sequence_model.pad_id
        self.bos_id = sequence_model.bos_id
        self.eos_id = sequence_model.eos_id
        self.x_id = sequence_model.x_id

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint,
        *,
        sequence_model_path=_DEFAULT_SEQUENCE_MODEL,
        text_model_path=_DEFAULT_TEXT_MODEL,
        load_device="cpu",
    ):
        """Load both encoders from a state dictionary or a checkpoint containing state_dict."""
        sequence_config = AutoConfig.from_pretrained(str(sequence_model_path))
        sequence_model = EsmForEnzymeArt(sequence_config)
        text_config = AutoConfig.from_pretrained(text_model_path)
        text_model = AutoModelForMaskedLM.from_config(text_config)
        model = cls(sequence_model, text_model)

        saved = torch.load(checkpoint, map_location=load_device, weights_only=False)
        weights = {
            name.removeprefix("model."): value
            for name, value in saved.get("state_dict", saved).items()
        }
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if missing:
            print(f"[EnzymeArt] Missing keys during load: {missing}")
        if unexpected:
            print(f"[EnzymeArt] Unexpected keys during load: {unexpected}")
        return model

    def forward(
        self,
        sequence_ids: Tensor,
        function_features: Tensor,
        *,
        include_hidden: bool = False,
    ) -> Union[Tensor, tuple[Tensor, Tensor]]:
        """Return token logits, optionally paired with the final hidden states."""
        prediction = self.net(input_ids=sequence_ids, func=function_features)
        if include_hidden:
            return prediction["logits"], prediction["last_hidden_state"]
        return prediction["logits"]

    @torch.no_grad()
    def _embed_description(self, text_ids: Tensor) -> Tensor:
        return self.opt.base_model(text_ids, return_dict=True).last_hidden_state

    def _residue_logits(self, sequence_ids, text_ids, score_dtype):
        features = self._embed_description(text_ids)
        logits = self(sequence_ids, features).to(dtype=score_dtype)
        logits[..., [self.mask_id, self.x_id, self.pad_id, self.bos_id, self.eos_id]] = -math.inf
        return logits

    def _resample_repeats(self, proposals, log_scores, text_ids):
        repeated = sampling.repeated_token_positions(proposals, ratio=0.25)
        rows = repeated.any(dim=1).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            return

        selected = repeated[rows]
        sequences = proposals[rows].masked_fill(selected, self.mask_id)
        scores = log_scores[rows]
        logits = self._residue_logits(sequences, text_ids[rows].int(), scores.dtype)
        filtered = sampling.filter_top_p(logits, top_p=0.9)
        replacements, replacement_scores = sampling.sample_gumbel(filtered, noise_scale=1.0)
        sequences.masked_scatter_(selected, replacements[selected])
        scores.masked_scatter_(selected, replacement_scores[selected])
        proposals[rows] = sequences
        log_scores[rows] = scores

    def _draw_proposals(self, sequence_ids, text_ids, scores, editable):
        logits = self._residue_logits(sequence_ids, text_ids, scores.dtype)
        logits[..., 24:32] = -math.inf
        proposed_ids, proposed_scores = sampling.sample_gumbel(logits, noise_scale=0.9)
        self._resample_repeats(proposed_ids, proposed_scores, text_ids)
        return (
            torch.where(editable, proposed_ids, sequence_ids),
            torch.where(editable, proposed_scores, scores),
        )

    def _editable_positions(self, sequence_ids, fixed_positions):
        editable = sequence_ids.ne(self.pad_id) & sequence_ids.ne(self.bos_id) & sequence_ids.ne(self.eos_id)
        if fixed_positions is not None:
            editable &= ~fixed_positions
        return editable

    @torch.no_grad()
    def sample_sequences(
        self,
        sequence_ids: Tensor,
        text_ids: Tensor,
        rounds: int,
        fixed_positions: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Return token IDs and per-token scores with the same shape as sequence_ids.

        True entries in fixed_positions preserve the corresponding input tokens.
        """
        pending = self._editable_positions(sequence_ids, fixed_positions)
        sampled = sequence_ids.masked_fill(pending, self.mask_id)
        scores = torch.zeros_like(sampled, dtype=torch.float)

        for iteration in tqdm(range(1, rounds + 1), desc="Decoding"):
            editable = self._editable_positions(sampled, fixed_positions)
            proposed_ids, proposed_scores = self._draw_proposals(sampled, text_ids, scores, editable)

            rate = 1 - iteration / rounds
            cutoff = (editable.sum(dim=1, keepdim=True).to(scores.dtype) * rate).long()
            ranked = proposed_scores.masked_fill(~editable, 1000.0)
            remask = sampling.mask_below_noisy_rank(ranked, cutoff, noise_scale=0.5 * rate)
            accept = pending & ~remask

            sampled.masked_fill_(remask, self.mask_id)
            sampled.masked_scatter_(accept, proposed_ids[accept])
            scores.masked_fill_(remask, -math.inf)
            scores.masked_scatter_(accept, proposed_scores[accept])
            pending = remask

        return sampled, scores
