from __future__ import annotations

import importlib.util
import json
import os
import subprocess

from ..io.paths import PACKAGE_DIR


MODEL_ID = "biohub/ESMC-300M-hf"
WORKER_PYTHON = "ENZYMEART_ESMC_PYTHON"


def run_esmc(operation, sequences, *, model_path=MODEL_ID, tokenizer_path=None, device=None, **options):
    """Return one embedding, masked string or pseudo-perplexity score per input.

    The operation is "embed", "mask" or "pppl". Results follow input order.
    ENZYMEART_ESMC_PYTHON selects a separate interpreter when set.
    """
    sequences = list(sequences)
    if not sequences:
        return []

    request = {
        "operation": operation,
        "sequences": sequences,
        "model_path": str(model_path),
        "tokenizer_path": str(tokenizer_path) if tokenizer_path is not None else None,
        "device": str(device) if device is not None else None,
        **options,
    }
    if not (python := os.environ.get(WORKER_PYTHON)):
        return _execute(**request)

    environment = os.environ.copy()
    package_parent = str(PACKAGE_DIR.parent)
    python_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        os.pathsep.join((package_parent, python_path)) if python_path else package_parent
    )
    process = subprocess.run(
        [python, "-m", "enzymeart.runtime.esmc_worker"],
        input=json.dumps(request),
        env=environment,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    return json.loads(process.stdout)


def _execute(operation, sequences, model_path, device, tokenizer_path=None, **options):
    if operation not in {"embed", "mask", "pppl"}:
        raise ValueError(f"Unknown ESMC operation: {operation}")
    try:
        esmc_module = importlib.util.find_spec("transformers.models.esmc")
    except ModuleNotFoundError:
        esmc_module = None
    if esmc_module is None:
        raise RuntimeError(
            "This Python environment has no native ESMC support. Install the "
            "EnzymeArt package and its dependencies in the environment running ESMC."
        )

    import torch
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path, trust_remote_code=False)
    model_class = AutoModel if operation == "embed" else AutoModelForMaskedLM
    model = model_class.from_pretrained(model_path, trust_remote_code=False).to(device).eval()

    if operation == "embed":
        vectors = []
        with torch.inference_mode():
            for sequence in sequences:
                batch = tokenizer(sequence, return_tensors="pt").to(device)
                states = model(**batch).last_hidden_state
                vectors.append(states.mean(dim=1).squeeze(0).float().cpu().tolist())
        return vectors

    if operation == "mask":
        from .esmc_ops import mask_sequence

        return [mask_sequence(seq, tokenizer, model, device=device, **options) for seq in sequences]

    from .esmc_ops import batch_pseudo_perplexity

    return batch_pseudo_perplexity(model, tokenizer, sequences, device=device, **options)
