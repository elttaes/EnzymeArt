from pathlib import Path
from typing import Iterable, Iterator

from .paths import PathLike

FastaRecord = tuple[str, str]


def read_fasta(path: PathLike) -> Iterator[FastaRecord]:
    """Yield (header, sequence) pairs, joining wrapped lines and omitting the leading >."""
    header = None
    lines = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(lines)
                header = line[1:].strip() or "sequence"
                lines = []
            else:
                lines.append(line)
    if header is not None:
        yield header, "".join(lines)


def write_fasta(
    path: PathLike, records: Iterable[FastaRecord], append: bool = False, *, overwrite: bool = True
) -> Path:
    """Write (header, sequence) pairs and return the absolute output path.

    Set overwrite=False to require a new file. Appending preserves existing records.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else ("w" if overwrite else "x")
    with output.open(mode, encoding="utf-8") as handle:
        for header, sequence in records:
            handle.write(f">{header}\n{sequence}\n")
    return output.resolve()
