from pathlib import Path

from ..config import (
    DEFAULT_INVERSE_BACKEND,
    DEFAULT_PROMPT,
    DEFAULT_SUBSTRATE,
    DESIGN_ROUNDS,
    MASK_RATIO,
    REDESIGN_ROUNDS,
    WORKFLOW_LENGTH,
    positive_int,
)
from ..io import PathLike, read_fasta
from ..io.json import write_json
from ..io.paths import (
    DEFAULT_CHECKPOINT,
    DEFAULT_OUTPUT_DIR,
    DESIGNED_FASTA,
    INVERSE_FASTA,
    REDESIGNED_FASTA,
    check_workflow_output,
)
from .backends import default_backends
from .interfaces import WorkflowBackends, WorkflowResult
from .results import collect_samples, merge_kinetics, merge_perplexity, summarize


def _redesign(backends, source, destination, prompt, rounds):
    records = list(read_fasta(source))
    if not records:
        return None
    masked = backends.mask_many((sequence for _, sequence in records), mask_ratio=MASK_RATIO)
    if len(masked) != len(records):
        raise ValueError("Masking backend returned a different number of sequences.")
    for index, ((header, _), sequence) in enumerate(zip(records, masked)):
        path = backends.design_from_masked_sequence(
            sequence, function_prompt=prompt, sample_count=1, max_iter=rounds,
            output_path=destination, sequence_id=header.replace(" ", "_"), append=index > 0,
        )
    return path


def run_workflow(
    prompt: str = DEFAULT_PROMPT,
    *,
    output_dir: PathLike = DEFAULT_OUTPUT_DIR,
    inverse_backend: str | None = None,
    sequence_length: int = WORKFLOW_LENGTH,
    substrate: str = DEFAULT_SUBSTRATE,
    checkpoint: PathLike | None = None,
    rounds: int | None = None,
    backends: WorkflowBackends | None = None,
) -> WorkflowResult:
    """Run all stages and return output paths and warnings.

    Configure checkpoint and inverse_backend on default_backends() when
    supplying backends. The summary path is None if no structures or samples
    are available to finish the workflow.
    """
    positive_int(sequence_length, "sequence_length")
    if rounds is not None:
        positive_int(rounds, "rounds")
    if backends is None:
        backends = default_backends(
            inverse_backend=DEFAULT_INVERSE_BACKEND if inverse_backend is None else inverse_backend,
            checkpoint=DEFAULT_CHECKPOINT if checkpoint is None else checkpoint,
        )
    elif inverse_backend is not None or checkpoint is not None:
        raise ValueError(
            "Cannot combine backends with checkpoint or inverse_backend. "
            "Pass those options to default_backends() instead."
        )
    output = Path(output_dir).resolve()
    check_workflow_output(output)
    sequences = output / "sequences"
    sequences.mkdir(parents=True, exist_ok=True)
    structures = output / "structures"
    warnings = []

    def warn(message):
        warnings.append(message)
        print(message)

    def optional(label, operation, *args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            warn(f"{label} failed: {exc}")
            return []

    print("Stage 1/6: sequence design")
    designed = backends.generate_sequences(
        prompt, batch_count=1, batch_size=2, sequence_length=sequence_length,
        max_iter=DESIGN_ROUNDS if rounds is None else rounds, output_path=sequences / DESIGNED_FASTA,
    )
    files = {"design": designed}

    print("Stage 2/6: structure prediction")
    folds = {"design": backends.predict_structures(fasta_path=designed, output_dir=structures / "design")}
    pdb_paths = [output / row["path"] for row in folds["design"] if row.get("path")]
    if not pdb_paths:
        warn("No structures were produced.")
        return WorkflowResult(output, None, tuple(warnings))

    print("Stage 3/6: inverse folding")
    files["inverse"] = backends.inverse_fold_structures(pdb_paths, output_fasta=sequences / INVERSE_FASTA)
    folds["inverse"] = optional(
        "Inverse structure prediction", backends.predict_structures,
        fasta_path=files["inverse"], output_dir=structures / "inverse",
    )

    print("Stage 4/6: masked redesign")
    redesigned = _redesign(
        backends, designed, sequences / REDESIGNED_FASTA, prompt,
        REDESIGN_ROUNDS if rounds is None else rounds,
    )
    if redesigned is None:
        warn("No sequences were available for redesign.")
    else:
        files["masked"] = redesigned
        folds["masked"] = optional(
            "Redesigned structure prediction", backends.predict_structures,
            fasta_path=redesigned, output_dir=structures / "masked",
        )

    print("Stage 5/6: kinetics prediction")
    samples = collect_samples(files, substrate)
    if not samples:
        warn("No sequences were available for scoring.")
        return WorkflowResult(output, None, tuple(warnings))
    kinetics = merge_kinetics(
        samples,
        backends.predict_kcat(samples, substrate=substrate),
        backends.predict_km(samples, substrate=substrate),
    )
    write_json(output / "kinetics.json", kinetics)

    print("Stage 6/6: language-model perplexity")
    pppl = optional("pPPL evaluation", backends.predict_pppl, samples, batch_size=32)
    ppl = optional("PPL evaluation", backends.predict_ppl, samples)
    scores = []
    if pppl or ppl:
        scores = merge_perplexity(samples, pppl, ppl)
        write_json(output / "perplexity.json", scores)
    else:
        warn("No perplexity metrics were computed.")

    summary = summarize(kinetics, folds, scores, output_dir=output)
    for field, label in (
        ("kcat_prediction", "kcat"), ("km_prediction", "Km"), ("pppl", "pPPL"), ("ppl", "PPL")
    ):
        missing = sum(row.get(field) is None for row in summary)
        if missing:
            warn(f"{label} missing for {missing} of {len(summary)} samples.")
    summary_path = output / "summary.json"
    write_json(summary_path, summary)
    print(f"Saved {len(samples)} records to {summary_path}")
    return WorkflowResult(output, summary_path, tuple(warnings))
