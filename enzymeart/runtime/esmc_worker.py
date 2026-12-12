import contextlib
import json
import sys


def main() -> None:
    """Read one JSON request from stdin and write the JSON result to stdout."""
    with contextlib.redirect_stdout(sys.stderr):
        from enzymeart.runtime.esmc import _execute

        result = _execute(**json.load(sys.stdin))
    json.dump(result, sys.stdout)


if __name__ == "__main__":
    main()
