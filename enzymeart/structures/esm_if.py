#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from ..io import write_fasta
from ..io.paths import DEFAULT_SEQUENCES, INVERSE_FASTA

DEFAULT_CHAIN_IDS = "A"
DEFAULT_OUTPUT_FASTA = DEFAULT_SEQUENCES / INVERSE_FASTA


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample amino-acid sequences for a given PDB structure using "
            "Meta AI's ESM inverse folding model."
        )
    )
    parser.add_argument(
        "pdb_path",
        type=Path,
        help="Path to the input structure (PDB or mmCIF).",
    )
    parser.add_argument(
        "--chain-ids",
        default=DEFAULT_CHAIN_IDS,
        help="Comma-separated list of chain identifiers to include (default: A).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature; lower values make predictions more deterministic.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Number of independent sequences to sample.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Computation device to use, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducibility.",
    )
    parser.add_argument(
        "--save-to",
        type=Path,
        default=None,
        help="Optional output file to store sampled sequences.",
    )
    return parser.parse_args()


def _parse_chain_ids(chain_argument: str) -> List[str]:
    chain_list = [c.strip() for c in chain_argument.split(",") if c.strip()]
    if not chain_list:
        raise ValueError("At least one chain ID must be specified.")
    return chain_list


def load_model(device: str):
    """Return an ESM-IF model in evaluation mode on the requested device."""
    import torch
    from esm.pretrained import esm_if1_gvp4_t16_142M_UR50

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but not available.")
    model, _ = esm_if1_gvp4_t16_142M_UR50()
    return model.eval().to(device)


def load_coords(pdb_path: Path, chain_ids: Sequence[str]):
    """Return coordinates and native sequences keyed by the requested chain IDs."""
    if not pdb_path.is_file():
        raise FileNotFoundError(f"Structure file not found: {pdb_path}")

    from esm.inverse_folding.multichain_util import load_complex_coords

    return load_complex_coords(str(pdb_path), list(chain_ids))


def sample_sequences(
    model,
    coords,
    chain_ids: Sequence[str],
    *,
    temperature: float,
    num_samples: int,
) -> List[Dict[str, str]]:
    """Return one mapping from chain ID to sequence per sample."""
    import torch
    from esm.inverse_folding.multichain_util import sample_sequence_in_complex

    with torch.no_grad():
        return [
            {
                chain_id: sample_sequence_in_complex(
                    model, coords, chain_id, temperature=temperature
                )
                for chain_id in chain_ids
            }
            for _ in range(num_samples)
        ]


def _set_seed(seed: Optional[int]) -> None:
    if seed is not None:
        import torch

        torch.manual_seed(seed)


def inverse_fold_structures(
    pdb_paths: Sequence[Path],
    *,
    chain_ids: str = DEFAULT_CHAIN_IDS,
    samples_per_structure: int = 1,
    temperature: float = 1.0,
    output_fasta: Path = DEFAULT_OUTPUT_FASTA,
    device: Optional[str] = None,
    seed: Optional[int] = None,
) -> Path:
    """Write one FASTA record per sampled chain and return the absolute file path.

    The chain_ids argument is a comma-separated string. Headers identify the
    structure, one-based sample number and chain.
    """
    pdb_list = [Path(path) for path in pdb_paths if path]
    if not pdb_list:
        raise ValueError("At least one PDB path is required for inverse folding.")
    resolved_chain_ids = _parse_chain_ids(chain_ids)

    _set_seed(seed)
    model = load_model(device or "cpu")

    records = []
    for pdb_path in pdb_list:
        coords, _ = load_coords(pdb_path, resolved_chain_ids)
        samples = sample_sequences(
            model,
            coords,
            resolved_chain_ids,
            temperature=temperature,
            num_samples=samples_per_structure,
        )

        base_id = pdb_path.stem or "structure"
        for sample_idx, sample in enumerate(samples, start=1):
            for chain_id, sequence in sorted(sample.items()):
                records.append((f"{base_id}_s{sample_idx}_chain{chain_id}", sequence))

    return write_fasta(output_fasta, records)


def format_sequences(samples: Iterable[Dict[str, str]]) -> str:
    """Format each sample as a numbered block with chains sorted by ID."""
    formatted_blocks = []
    for idx, sample in enumerate(samples, start=1):
        chains = [
            f"  Chain {chain_id}: {sequence}"
            for chain_id, sequence in sorted(sample.items())
        ]
        formatted_blocks.append(f"Sample {idx}:\n" + "\n".join(chains))
    return "\n\n".join(formatted_blocks)


def maybe_save(output_path: Optional[Path], text: str) -> None:
    """Write UTF-8 text when an output path is supplied."""
    if output_path is None:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    chain_ids = _parse_chain_ids(args.chain_ids)

    _set_seed(args.seed)

    print(f"Loading structure from {args.pdb_path} for chains {', '.join(chain_ids)}...")
    coords, native_sequences = load_coords(args.pdb_path, chain_ids)
    for chain_id in chain_ids:
        native = native_sequences.get(chain_id, "")
        if native:
            print(f"Native chain {chain_id}: {native}")

    print("Loading ESM-IF model...")
    model = load_model(args.device)

    print(
        f"Sampling {args.samples} sequence(s) "
        f"with temperature={args.temperature} on {args.device}..."
    )
    samples = sample_sequences(
        model,
        coords,
        chain_ids,
        temperature=args.temperature,
        num_samples=args.samples,
    )
    formatted = format_sequences(samples)
    print("\n" + formatted)
    maybe_save(args.save_to, formatted)
    if args.save_to:
        print(f"\nSaved sequences to {args.save_to}")


if __name__ == "__main__":
    main()
