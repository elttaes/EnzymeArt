"""Sample sequences from PDB structures using ProteinMPNN."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import List, Optional, Sequence, Tuple, Union

from ..io import read_fasta, write_fasta
from ..io.paths import DEFAULT_SEQUENCES, INVERSE_FASTA, PROTEIN_MPNN_SCRIPT

DEFAULT_CHAIN_IDS = "A"
DEFAULT_MODEL_NAME = "v_48_020"
DEFAULT_OUTPUT_FASTA = DEFAULT_SEQUENCES / INVERSE_FASTA


def _normalize_chain_ids(chain_ids: Optional[Union[str, Sequence[str]]]) -> str:
    if chain_ids is None:
        return ""
    if isinstance(chain_ids, str):
        return " ".join(chain_ids.replace(",", " ").split())
    return " ".join(str(chain_id).strip() for chain_id in chain_ids if str(chain_id).strip())


def _extract_samples(seq_file: Path, base_id: str) -> List[Tuple[str, str]]:
    """Skip the native FASTA record and join each sample's chains into one sequence."""
    records = read_fasta(seq_file)
    next(records, None)
    return [
        (f"{base_id}_mpnn_s{index}", sequence.replace("/", ""))
        for index, (_, sequence) in enumerate(records, start=1)
    ]


def inverse_fold_structures(
    pdb_paths: Sequence[Path],
    *,
    chain_ids: Optional[Union[str, Sequence[str]]] = DEFAULT_CHAIN_IDS,
    samples_per_structure: int = 1,
    temperature: Union[float, str] = 0.1,
    output_fasta: Path = DEFAULT_OUTPUT_FASTA,
    model_name: str = DEFAULT_MODEL_NAME,
    use_soluble_model: bool = False,
    ca_only: bool = False,
    seed: Optional[int] = None,
    batch_size: int = 1,
) -> Path:
    """Write ProteinMPNN samples to a single FASTA file and return its absolute path.

    Each record combines the sampled chains for one structure. Headers contain
    the structure name and a one-based sample number.
    """
    pdb_list = [Path(path) for path in pdb_paths if path]
    if not pdb_list:
        raise ValueError("At least one PDB path is required for ProteinMPNN.")
    missing = [str(path) for path in pdb_list if not path.exists()]
    if missing:
        raise FileNotFoundError(f"PDB paths not found: {', '.join(missing)}")

    command = [
        sys.executable,
        str(PROTEIN_MPNN_SCRIPT),
        "--suppress_print", "1",
        "--pdb_path_chains", _normalize_chain_ids(chain_ids),
        "--num_seq_per_target", str(max(1, int(samples_per_structure))),
        "--sampling_temp", str(temperature),
        "--model_name", model_name,
        "--seed", str(seed or 0),
        "--batch_size", str(max(1, int(batch_size))),
    ]
    if use_soluble_model:
        command.append("--use_soluble_model")
    if ca_only:
        command.append("--ca_only")

    all_records = []
    with TemporaryDirectory(prefix="enzymeart-proteinmpnn-") as work_dir:
        for index, pdb_path in enumerate(pdb_list):
            run_dir = Path(work_dir) / str(index)
            subprocess.run(
                [*command, "--pdb_path", str(pdb_path), "--out_folder", str(run_dir)],
                check=True,
            )
            seq_files = sorted((run_dir / "seqs").glob("*.fa"))
            if not seq_files:
                raise FileNotFoundError(f"ProteinMPNN produced no FASTA for {pdb_path}")
            all_records.extend(_extract_samples(seq_files[0], pdb_path.stem or "structure"))

    if not all_records:
        raise RuntimeError("ProteinMPNN did not return any sampled sequences.")

    return write_fasta(output_fasta, all_records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb_paths", type=Path, nargs="+")
    parser.add_argument("--chain-ids", default=DEFAULT_CHAIN_IDS)
    parser.add_argument("--samples", type=int, dest="samples_per_structure", default=1)
    parser.add_argument("--temperature", default="0.1")
    parser.add_argument("--output-fasta", type=Path, default=DEFAULT_OUTPUT_FASTA)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--use-soluble-model", action="store_true")
    parser.add_argument("--ca-only", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    print(inverse_fold_structures(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
