from __future__ import annotations

import argparse
from typing import TYPE_CHECKING, Iterable, Optional, Union

from ..config import MASK_RATIO
from ..runtime.esmc import MODEL_ID, run_esmc

if TYPE_CHECKING:
    import torch


DEFAULT_MLM_PATH = MODEL_ID


class ESMCMasker:
    """Mask low-confidence residues with the ESMC model and tokenizer."""

    def __init__(
        self,
        *,
        tokenizer_path: Optional[str] = None,
        mlm_path: str = DEFAULT_MLM_PATH,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.device = device
        self.tokenizer_path = tokenizer_path or mlm_path
        self.mlm_path = mlm_path

    def mask(
        self,
        sequence: str,
        *,
        mask_ratio: float = MASK_RATIO,
    ) -> str:
        """Return one sequence with low-confidence residues replaced by mask tokens."""
        return self.mask_many([sequence], mask_ratio=mask_ratio)[0]

    def mask_many(
        self,
        sequences: Iterable[str],
        *,
        mask_ratio: float = MASK_RATIO,
    ) -> list[str]:
        """Return masked sequences in input order, or an empty list for an empty iterable."""
        return run_esmc(
            "mask",
            sequences,
            model_path=self.mlm_path,
            tokenizer_path=self.tokenizer_path,
            mask_ratio=mask_ratio,
            device=self.device,
        )


def mask_low_confidence_sequence(
    sequence: str,
    *,
    mask_ratio: float = MASK_RATIO,
    tokenizer_path: Optional[str] = None,
    mlm_path: str = DEFAULT_MLM_PATH,
    device: Optional[Union[str, torch.device]] = None,
) -> str:
    """Return a masked sequence using the specified ESMC model and tokenizer."""
    masker = ESMCMasker(
        tokenizer_path=tokenizer_path,
        mlm_path=mlm_path,
        device=device,
    )
    return masker.mask(sequence, mask_ratio=mask_ratio)


def main():
    parser = argparse.ArgumentParser(description="Mask a single sequence with an MLM model and print the result.")
    parser.add_argument(
        "--sequence",
        type=str,
        required=True,
        help="Input amino acid sequence."
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        help="Path to load the tokenizer. Defaults to the masked language model path."
    )
    parser.add_argument(
        "--mlm_path",
        type=str,
        default=DEFAULT_MLM_PATH,
        help="Path to load the masked language model."
    )
    parser.add_argument(
        "--mask_ratio",
        type=float,
        default=MASK_RATIO,
        help="Fraction of residues to mask (default %(default)s)."
    )
    args = parser.parse_args()

    masked = mask_low_confidence_sequence(
        args.sequence.strip(),
        tokenizer_path=args.tokenizer_path,
        mlm_path=args.mlm_path,
        mask_ratio=args.mask_ratio,
    )
    print(masked)


if __name__ == "__main__":
    main()


__all__ = ["mask_low_confidence_sequence", "ESMCMasker"]
