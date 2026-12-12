"""Predict protein structures from FASTA sequences using ESMFold."""

from __future__ import annotations

import argparse
import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Union

from ..io import read_fasta
from ..io.paths import DEFAULT_SEQUENCES, DEFAULT_STRUCTURES, DESIGNED_FASTA

if TYPE_CHECKING:
    import torch

    from ..workflow.interfaces import FoldRecord


DEFAULT_FASTA = DEFAULT_SEQUENCES / DESIGNED_FASTA
PDB_DIR = DEFAULT_STRUCTURES / "design"
DEFAULT_MODEL_DIR = "facebook/esmfold_v1"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_model(
    model_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
    device: Optional[str] = None,
    chunk_size: int = 64,
):
    """Return the cached tokenizer, ESMFold model and device name for this configuration."""
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading ESMFold model from %s onto %s", model_dir, resolved_device)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = EsmForProteinFolding.from_pretrained(model_dir)
    model = model.to(resolved_device)
    model.trunk.set_chunk_size(chunk_size)
    model.eval()
    return tokenizer, model, resolved_device


def convert_outputs_to_pdb(outputs) -> List[str]:
    """Return one PDB string per batch item, with pLDDT in the B-factor column."""
    from transformers.models.esm.openfold_utils.feats import atom14_to_atom37
    from transformers.models.esm.openfold_utils.protein import Protein, to_pdb

    atom_positions = atom14_to_atom37(outputs["positions"][-1], outputs).float().cpu().numpy()
    atom_mask = outputs["atom37_atom_exists"].float().cpu().numpy()
    aatype = outputs["aatype"].cpu().numpy()
    residue_index = outputs["residue_index"].cpu().numpy() + 1
    plddt = outputs["plddt"].float().cpu().numpy()
    chain_index = outputs.get("chain_index")
    if chain_index is not None:
        chain_index = chain_index.cpu().numpy()

    return [
        to_pdb(Protein(
            aatype=aatype[i],
            atom_positions=atom_positions[i],
            atom_mask=atom_mask[i],
            residue_index=residue_index[i],
            b_factors=plddt[i],
            chain_index=chain_index[i] if chain_index is not None else None,
        ))
        for i in range(aatype.shape[0])
    ]


def sanitize_id(raw_id: str, fallback: str) -> str:
    """Keep letters, digits, hyphens and underscores, using fallback for an empty result."""
    cleaned = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_id)
    cleaned = cleaned.strip("_")
    return cleaned or fallback


def _get_output_value(outputs: Any, key: str):
    if isinstance(outputs, dict):
        return outputs.get(key)
    return getattr(outputs, key, None)


def _batch_mean(values: Any) -> Optional[torch.Tensor]:
    """Average all non-batch dimensions, returning None for missing or unreadable values."""
    if values is None:
        return None
    import torch

    try:
        tensor = torch.as_tensor(values)
    except Exception:
        return None
    if tensor.ndim == 0:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.reshape(tensor.shape[0], -1)
    return tensor.float().mean(dim=1)


def predict_structures(
    fasta_path: Path = DEFAULT_FASTA,
    *,
    output_dir: Optional[Path] = None,
    model_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
    device: Optional[str] = None,
    chunk_size: int = 64,
) -> list[FoldRecord]:
    """Write a numbered PDB file for each nonempty FASTA record.

    Return the absolute path, sequence identifiers and confidence metrics
    for each file. Sequence indices start at zero and PDB numbers at one.
    """
    import torch
    from tqdm import tqdm

    fasta_path = Path(fasta_path)
    output_dir = Path(output_dir) if output_dir is not None else PDB_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer, model, resolved_device = load_model(model_dir, device, chunk_size)
    logger.info("Folding sequences from %s", fasta_path)

    saved_records: list[FoldRecord] = []
    seq_iter = read_fasta(fasta_path)
    for seq_idx, (header, seq) in enumerate(tqdm(seq_iter, desc="Predicting")):
        if not seq:
            logger.warning("Skipping empty sequence at index %d", seq_idx)
            continue

        tokenized_input = tokenizer(
            [seq], return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(resolved_device)
        device_type = "cuda" if resolved_device.startswith("cuda") else "cpu"
        with torch.autocast(device_type=device_type, enabled=device_type == "cuda"):
            with torch.no_grad():
                output = model(tokenized_input)
        pdb_strings = convert_outputs_to_pdb(output)
        plddt_scores = _batch_mean(_get_output_value(output, "plddt"))
        ptm_scores = _batch_mean(_get_output_value(output, "ptm"))

        seq_id = sanitize_id(header.split()[0], f"seq_{seq_idx+1}")
        for pdb_idx, pdb_str in enumerate(pdb_strings):
            pdb_index = len(saved_records) + 1
            pdb_path = output_dir / f"{pdb_index}.pdb"
            with open(pdb_path, "w") as handle:
                handle.write(pdb_str)
            mean_plddt = (
                float(plddt_scores[pdb_idx].item()) if plddt_scores is not None else None
            )
            ptm = float(ptm_scores[pdb_idx].item()) if ptm_scores is not None else None
            saved_records.append(
                {
                    "path": pdb_path.resolve(),
                    "pdb_index": pdb_index,
                    "sequence_index": seq_idx,
                    "sequence_id": seq_id,
                    "raw_header": header,
                    "mean_plddt": mean_plddt,
                    "ptm": ptm,
                }
            )
            logger.info(
                "Saved PDB #%d for sequence %s to %s",
                pdb_index,
                header.split()[0],
                pdb_path,
            )

    return saved_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fasta_path", type=Path, nargs="?", default=DEFAULT_FASTA)
    parser.add_argument("--output-dir", type=Path, default=PDB_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", help="PyTorch device, for example cuda:1 or cpu.")
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    predict_structures(**vars(args))


if __name__ == "__main__":
    main()
