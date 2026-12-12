import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence


def write_json(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Replace the destination only after writing a complete, strict JSON array."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary:
            json.dump(records, temporary, allow_nan=False, indent=2, ensure_ascii=False)
            temporary.write("\n")
        pending.replace(path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise
