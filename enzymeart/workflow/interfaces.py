from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence, TypedDict

from ..io.paths import PathLike


class _Candidate(TypedDict):
    id: str
    source: str
    header: str


class Sample(_Candidate):
    sequence: str
    substrate: str


class _Structure(TypedDict):
    path: PathLike


class FoldRecord(_Structure, total=False):
    """Identify an input by its zero-based index or its source-qualified sample ID."""

    source: str
    sequence_index: int
    sequence_id: str
    raw_header: str
    pdb_index: int | None
    mean_plddt: float | None
    ptm: float | None


class KineticPrediction(TypedDict):
    id: str
    prediction: float | None


class PpplPrediction(TypedDict):
    id: str
    pppl: float | None


class PplPrediction(TypedDict):
    id: str
    ppl: float | None


class KineticsRow(_Candidate):
    substrate: str
    kcat_prediction: float | None
    km_prediction: float | None


class PerplexityRow(_Candidate):
    pppl: float | None
    ppl: float | None


class _StructureFields(TypedDict, total=False):
    pdb_path: str
    pdb_index: int | None
    mean_plddt: float | None
    ptm: float | None


class SummaryRow(KineticsRow, _StructureFields):
    pppl: float | None
    ppl: float | None


class GenerateSequences(Protocol):
    def __call__(
        self, function_prompt: str, /, *, batch_count: int, batch_size: int,
        sequence_length: int, max_iter: int, output_path: Path
    ) -> Path: ...


class RedesignSequence(Protocol):
    def __call__(
        self, masked_sequence: str, /, *, function_prompt: str, sample_count: int,
        max_iter: int, output_path: Path, sequence_id: str, append: bool
    ) -> Path: ...


class FoldStructures(Protocol):
    def __call__(self, *, fasta_path: Path, output_dir: Path) -> Sequence[FoldRecord]: ...


class InverseFoldStructures(Protocol):
    def __call__(self, pdb_paths: Sequence[Path], /, *, output_fasta: Path) -> Path: ...


class MaskSequences(Protocol):
    def __call__(self, sequences: Iterable[str], /, *, mask_ratio: float) -> Sequence[str]: ...


class ScoreKinetics(Protocol):
    def __call__(self, samples: Sequence[Sample], /, *, substrate: str) -> Sequence[KineticPrediction]: ...


class ScorePseudoPerplexity(Protocol):
    def __call__(self, samples: Sequence[Sample], /, *, batch_size: int) -> Sequence[PpplPrediction]: ...


class ScorePerplexity(Protocol):
    def __call__(self, samples: Sequence[Sample], /) -> Sequence[PplPrediction]: ...


@dataclass(frozen=True)
class WorkflowBackends:
    generate_sequences: GenerateSequences
    design_from_masked_sequence: RedesignSequence
    predict_structures: FoldStructures
    inverse_fold_structures: InverseFoldStructures
    mask_many: MaskSequences
    predict_kcat: ScoreKinetics
    predict_km: ScoreKinetics
    predict_pppl: ScorePseudoPerplexity
    predict_ppl: ScorePerplexity


@dataclass(frozen=True)
class WorkflowResult:
    output_dir: Path
    summary_path: Path | None
    warnings: tuple[str, ...]
