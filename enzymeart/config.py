from dataclasses import dataclass

from .io.paths import DEFAULT_CHECKPOINT, RESOURCES, PathLike

DEFAULT_PROMPT = (
    "alcohol dehydrogenase (EC 1.1.1.1), Alcohol dehydrogenase, zinc-type, conserved site, "
    "GroES-like superfamily, Alcohol dehydrogenase-like, C-terminal, Alcohol dehydrogenase-like, "
    "N-terminal, NAD(P)-binding domain superfamily"
)
DEFAULT_INVERSE_BACKEND = "proteinmpnn"
DEFAULT_SUBSTRATE = "ethanol"
DESIGN_LENGTH = 300
WORKFLOW_LENGTH = 200
DESIGN_SAMPLES = 4
DESIGN_ROUNDS = 500
REDESIGN_ROUNDS = 100
MASK_RATIO = 0.15


def positive_int(value: int, name: str) -> int:
    """Validate counts and lengths shared by the CLI and Python entry points."""
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class GenerationConfig:
    checkpoint: PathLike = DEFAULT_CHECKPOINT
    sequence_model_path: PathLike = RESOURCES / "esm2_t30_150M_UR50D"
    text_model_path: PathLike = RESOURCES / "BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
    device: str | None = None
