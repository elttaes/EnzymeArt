from pathlib import Path

PathLike = str | Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
RESOURCES = PACKAGE_DIR / "resources"
PROTEIN_MPNN_SCRIPT = PACKAGE_DIR / "_vendor" / "proteinmpnn" / "protein_mpnn_run.py"

DEFAULT_CHECKPOINT = Path("checkpoints") / "enzymeart.ckpt"
DEFAULT_OUTPUT_DIR = Path("results")
DESIGNED_FASTA = "designed.fasta"
INVERSE_FASTA = "inverse_folded.fasta"
REDESIGNED_FASTA = "redesigned.fasta"
DEFAULT_SEQUENCES = DEFAULT_OUTPUT_DIR / "sequences"
DEFAULT_STRUCTURES = DEFAULT_OUTPUT_DIR / "structures"


def check_new_file(path: Path) -> None:
    """Reject file conflicts before loading a model or starting a workflow."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists at {path}. Choose a new --output-dir.")
    if not path.parent.is_dir() and (path.parent.exists() or path.parent.is_symlink()):
        raise NotADirectoryError(f"Expected an output directory at {path.parent}.")


def check_workflow_output(output: Path) -> None:
    """Reject existing workflow outputs before any stage writes to disk."""
    sequences = output / "sequences"
    structures = output / "structures"
    sources = [structures / source for source in ("design", "inverse", "masked")]

    for directory in (structures, *sources):
        if not directory.is_dir() and (directory.exists() or directory.is_symlink()):
            raise NotADirectoryError(f"Expected an output directory at {directory}.")
    for path in (
        output / "summary.json", output / "kinetics.json", output / "perplexity.json",
        sequences / DESIGNED_FASTA, sequences / INVERSE_FASTA, sequences / REDESIGNED_FASTA,
    ):
        check_new_file(path)
    for directory in sources:
        for path in directory.glob("*.pdb"):
            if path.stem.isdecimal():
                check_new_file(path)
