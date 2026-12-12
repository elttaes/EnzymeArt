"""Compute pseudo-perplexity (pPPL) with ESMC."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, List, Mapping, MutableMapping

from ..io import read_fasta
from ..io.paths import DEFAULT_OUTPUT_DIR, DEFAULT_SEQUENCES, DESIGNED_FASTA
from ..runtime.esmc import MODEL_ID, run_esmc

if TYPE_CHECKING:
    import torch


DEFAULT_MODEL_PATH = os.environ.get("ENZYMEART_PPPL_MODEL", MODEL_ID)


def predict_pppl(
    samples: Iterable[Mapping[str, str]],
    *,
    model_path: str | Path | None = None,
    batch_size: int = 256,
    device: torch.device | str | None = None,
    mask_tokens: bool = False,
) -> List[MutableMapping[str, float]]:
    """Return an id and pppl score for each sample containing a sequence.

    Missing IDs default to the zero-based input index. With mask_tokens=True,
    each position is masked in turn. The default scores unmasked inputs.
    """
    seqs: List[str] = []
    ids: List[str | int] = []
    for idx, sample in enumerate(samples):
        if "sequence" not in sample:
            raise ValueError(f"Sample {idx} is missing 'sequence'.")
        seqs.append(sample["sequence"])
        ids.append(sample.get("id", idx))

    scores = run_esmc(
        "pppl",
        seqs,
        model_path=str(model_path or DEFAULT_MODEL_PATH),
        batch_size=batch_size,
        device=str(device) if device is not None else None,
        mask_tokens=mask_tokens,
    )
    if len(ids) != len(scores):
        raise ValueError("ESMC returned a different number of scores than sequences.")
    return [{"id": sid, "pppl": score} for sid, score in zip(ids, scores)]


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, default=DEFAULT_SEQUENCES / DESIGNED_FASTA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR / "pppl.txt")
    parser.add_argument("--model-path", help="ESMC model ID or local model folder.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--mask-tokens", action="store_true")
    args = parser.parse_args()

    samples = (
        {"id": header.split()[0], "sequence": sequence}
        for header, sequence in read_fasta(args.fasta)
    )
    predictions = predict_pppl(
        samples,
        model_path=args.model_path,
        batch_size=args.batch_size,
        mask_tokens=args.mask_tokens,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for prediction in predictions:
            output.write(f"{prediction['pppl']}\n")
    print(f"Saved pPPL scores for {len(predictions)} sequences to {args.output}")


__all__ = ["predict_pppl", "DEFAULT_MODEL_PATH"]


if __name__ == "__main__":
    main()
