import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TypeVar

from ..io import read_fasta
from .interfaces import (
    FoldRecord,
    KineticPrediction,
    KineticsRow,
    PerplexityRow,
    PplPrediction,
    PpplPrediction,
    Sample,
    SummaryRow,
)

_Row = TypeVar("_Row", bound=Mapping[str, Any])


def collect_samples(files: dict[str, Path], substrate: str) -> list[Sample]:
    """Assign stable IDs from the source and zero-based FASTA record index."""
    return [
        {
            "id": f"{source}_{index}",
            "source": source,
            "header": header,
            "sequence": sequence,
            "substrate": substrate,
        }
        for source, path in files.items()
        for index, (header, sequence) in enumerate(read_fasta(path))
    ]


def _index(
    records: Iterable[_Row], label: str, *fields: str,
    expected: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, _Row]:
    """Validate returned records while allowing absent rows and explicit null scores."""
    rows = {}
    for record in records:
        key = record.get("id")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Missing or invalid ID for {label}: {key!r}")
        if key in rows:
            raise ValueError(f"Duplicate result ID {key!r} for {label}")
        rows[key] = record
    for key, record in rows.items():
        if expected is not None:
            if key not in expected:
                raise ValueError(f"Unknown result ID {key!r} for {label}")
            if "source" in record and record["source"] != expected[key]["source"]:
                raise ValueError(f"Wrong source for {label} ID {key!r}")
        for field in fields:
            if field not in record:
                raise ValueError(f"Missing {field!r} for {label} ID {key!r}")
    return rows


def merge_kinetics(
    samples: Sequence[Sample], kcat: Sequence[KineticPrediction], km: Sequence[KineticPrediction],
) -> list[KineticsRow]:
    """Keep one row per input sample, with None for either missing prediction."""
    inputs = _index(samples, "sample", "source", "header", "substrate")
    rates = _index(kcat, "kcat", "prediction", expected=inputs)
    constants = _index(km, "km", "prediction", expected=inputs)
    return [
        {
            "id": key,
            "source": sample["source"],
            "header": sample["header"],
            "substrate": sample["substrate"],
            "kcat_prediction": rates[key]["prediction"] if key in rates else None,
            "km_prediction": constants[key]["prediction"] if key in constants else None,
        }
        for key, sample in inputs.items()
    ]


def merge_perplexity(
    samples: Sequence[Sample], pppl: Sequence[PpplPrediction], ppl: Sequence[PplPrediction],
) -> list[PerplexityRow]:
    """Align both sets of scores with the input samples by ID."""
    inputs = _index(samples, "sample", "source", "header")
    pseudo = _index(pppl, "pppl", "pppl", expected=inputs)
    causal = _index(ppl, "ppl", "ppl", expected=inputs)
    return [
        {
            "id": key,
            "source": sample["source"],
            "header": sample["header"],
            "pppl": pseudo[key]["pppl"] if key in pseudo else None,
            "ppl": causal[key]["ppl"] if key in causal else None,
        }
        for key, sample in inputs.items()
    ]


def _structure_id(source: str, record: FoldRecord) -> str:
    """Prefer the index because sequence_id may be a non-unique FASTA header."""
    index = record.get("sequence_index")
    if index is not None:
        if type(index) is not int or index < 0:
            raise ValueError(f"Invalid sequence_index for {source}: {index!r}")
        return f"{source}_{index}"
    key = record.get("sequence_id")
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"Missing sequence_index or sequence_id for {source} structure")
    return key


def summarize(
    kinetics: Sequence[KineticsRow],
    structures: Mapping[str, Sequence[FoldRecord]],
    scores: Iterable[PerplexityRow],
    *,
    output_dir: Path,
) -> list[SummaryRow]:
    """Join results in input order. Relative structure paths use output_dir as their base."""
    inputs = _index(kinetics, "kinetics", "source", "header", "substrate", "kcat_prediction", "km_prediction")
    rows: dict[str, SummaryRow] = {
        key: {**row, "pppl": None, "ppl": None} for key, row in inputs.items()
    }
    for source, records in structures.items():
        for record in records:
            key = _structure_id(source, record)
            if key not in rows:
                raise ValueError(f"Unknown structure ID {key!r} for {source}")
            row = rows[key]
            if row["source"] != source or record.get("source", source) != source:
                raise ValueError(f"Wrong source for structure ID {key!r}")
            if "raw_header" in record and record["raw_header"] != row["header"]:
                raise ValueError(f"Wrong header for structure ID {key!r}")
            if "pdb_path" in row:
                raise ValueError(f"Duplicate structure ID {key!r}")
            path = record.get("path")
            if not isinstance(path, (str, Path)) or not str(path).strip():
                raise ValueError(f"Missing or invalid path for structure ID {key!r}")
            row.update(
                pdb_path=os.path.relpath(path, output_dir) if Path(path).is_absolute() else str(path),
                pdb_index=record.get("pdb_index"),
                mean_plddt=record.get("mean_plddt"),
                ptm=record.get("ptm"),
            )
    for key, score in _index(scores, "perplexity", "pppl", "ppl", expected=inputs).items():
        rows[key].update(pppl=score["pppl"], ppl=score["ppl"])
    return list(rows.values())
