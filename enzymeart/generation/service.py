from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Optional

from ..config import DESIGN_LENGTH, DESIGN_ROUNDS, DESIGN_SAMPLES, REDESIGN_ROUNDS, GenerationConfig, positive_int
from ..io import PathLike, write_fasta
from ..io.paths import DESIGNED_FASTA, REDESIGNED_FASTA, check_new_file


class EnzymeDesigner:
    """Generate sequences from enzyme function descriptions."""

    def __init__(self, config: GenerationConfig = GenerationConfig()):
        self.config = config
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return

        checkpoint = Path(self.config.checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"EnzymeArt checkpoint not found at {checkpoint}. Supply --checkpoint."
            )

        import torch
        from transformers import AutoTokenizer

        from .model import DiffusionProteinLanguageModel

        device = self.config.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = torch.device(device)
        model = DiffusionProteinLanguageModel.load_checkpoint(
            str(checkpoint),
            sequence_model_path=str(self.config.sequence_model_path),
            text_model_path=str(self.config.text_model_path),
        ).to(self._device).eval()
        self._sequence_tokenizer = model.tokenizer
        self._function_tokenizer = AutoTokenizer.from_pretrained(str(self.config.text_model_path))
        self._model = model

    def _sample(
        self,
        sequence_prompt: str,
        function_prompt: str,
        sample_count: int,
        max_iter: int,
        *,
        keep_unmasked: bool = False,
    ):
        import torch

        sequence_ids = self._sequence_tokenizer(
            [sequence_prompt] * sample_count, return_tensors="pt", padding=True, truncation=True
        ).input_ids.to(self._device)
        text_ids = self._function_tokenizer(
            [function_prompt] * sample_count,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).input_ids.to(self._device)

        fixed_positions = None
        if keep_unmasked:
            mask_token_id = self._sequence_tokenizer.mask_token_id
            if mask_token_id is None:
                raise ValueError("Sequence tokenizer does not define a mask token.")
            fixed_positions = sequence_ids.ne(mask_token_id) & sequence_ids.ne(
                self._sequence_tokenizer.pad_token_id
            )

        precision = torch.autocast(device_type="cuda") if self._device.type == "cuda" else nullcontext()
        with torch.no_grad(), precision:
            tokens, scores = self._model.sample_sequences(
                sequence_ids, text_ids, rounds=max_iter, fixed_positions=fixed_positions
            )

        for seq_tokens, token_scores in zip(tokens, scores):
            sequence = (
                self._sequence_tokenizer.decode(seq_tokens, skip_special_tokens=True)
                .replace(" ", "")
                .strip()
            )
            if sequence:
                yield float(token_scores.mean().item()), sequence

    def generate_sequences(
        self,
        function_prompt: str,
        *,
        batch_count: int = 1,
        batch_size: int = DESIGN_SAMPLES,
        sequence_length: int = DESIGN_LENGTH,
        max_iter: int = DESIGN_ROUNDS,
        output_path: Optional[PathLike] = None,
    ) -> Path:
        """Write generated sequences to FASTA and return the absolute path.

        Each header contains the mean token score. The destination must be a
        new file and defaults to designed.fasta.
        """
        positive_int(batch_count, "batch_count")
        positive_int(batch_size, "batch_size")
        positive_int(sequence_length, "sequence_length")
        positive_int(max_iter, "max_iter")
        destination = Path(output_path or DESIGNED_FASTA)
        check_new_file(destination)
        self._ensure_model()

        from tqdm import tqdm

        mask_token = self._sequence_tokenizer.mask_token or "<mask>"
        records = []
        for _ in tqdm(range(batch_count), desc="Generating"):
            samples = self._sample(mask_token * sequence_length, function_prompt, batch_size, max_iter)
            records.extend((str(score), sequence) for score, sequence in samples)

        output = write_fasta(destination, records, overwrite=False)
        print(f"Wrote {len(records)} sequences to {output}")
        return output

    def design_from_masked_sequence(
        self,
        masked_sequence: str,
        *,
        function_prompt: str,
        sample_count: int = 1,
        max_iter: int = REDESIGN_ROUNDS,
        output_path: Optional[PathLike] = None,
        sequence_id: Optional[str] = None,
        append: bool = False,
    ) -> Path:
        """Fill masked positions and return the absolute path to the FASTA file.

        Accept [MASK] or the tokenizer's mask token. Each header contains the
        sequence ID, a zero-based sample index and the score. The destination
        must be a new file unless append is true.
        """
        positive_int(sample_count, "sample_count")
        positive_int(max_iter, "max_iter")
        destination = Path(output_path or REDESIGNED_FASTA)
        if not append:
            check_new_file(destination)
        self._ensure_model()
        mask_token = self._sequence_tokenizer.mask_token or "<mask>"
        sequence_prompt = masked_sequence.replace("[MASK]", mask_token)
        base_id = sequence_id or "masked_seq"
        records = [
            (f"{base_id}_{index}|score={score:.4f}", sequence)
            for index, (score, sequence) in enumerate(
                self._sample(sequence_prompt, function_prompt, sample_count, max_iter, keep_unmasked=True)
            )
        ]
        return write_fasta(destination, records, append=append, overwrite=False)
