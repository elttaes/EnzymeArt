import argparse
from pathlib import Path
from typing import Optional, Sequence

from .config import (
    DEFAULT_INVERSE_BACKEND,
    DEFAULT_PROMPT,
    DEFAULT_SUBSTRATE,
    DESIGN_LENGTH,
    DESIGN_ROUNDS,
    DESIGN_SAMPLES,
    REDESIGN_ROUNDS,
    WORKFLOW_LENGTH,
    GenerationConfig,
    positive_int,
)
from .generation.service import EnzymeDesigner
from .io.paths import DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_DIR, DESIGNED_FASTA
from .workflow import WorkflowResult, run_workflow
from .workflow.backends import INVERSE_BACKENDS


def _positive_int(value: str) -> int:
    try:
        return positive_int(int(value), "value")
    except ValueError:
        raise argparse.ArgumentTypeError("must be a positive integer") from None


def _generation_arguments(
    parser: argparse.ArgumentParser, *, sequence_length: int, default_prompt: str = DEFAULT_PROMPT
) -> None:
    parser.add_argument(
        "prompt", nargs="?", default=default_prompt,
        help="Functional description used to guide sequence design. Defaults to alcohol dehydrogenase.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
        help="EnzymeArt checkpoint file (default: %(default)s).",
    )
    parser.add_argument(
        "--sequence-length", type=_positive_int, default=sequence_length,
        help="Sequence length in residues (default: %(default)s).",
    )


def _design(args: argparse.Namespace) -> None:
    designer = EnzymeDesigner(GenerationConfig(checkpoint=args.checkpoint))
    designer.generate_sequences(
        args.prompt,
        batch_size=args.sample_count,
        sequence_length=args.sequence_length,
        max_iter=args.rounds,
        output_path=args.output_dir / DESIGNED_FASTA,
    )


def _run(args: argparse.Namespace) -> WorkflowResult:
    return run_workflow(
        args.prompt,
        output_dir=args.output_dir,
        inverse_backend=args.inverse_backend,
        sequence_length=args.sequence_length,
        substrate=args.substrate,
        checkpoint=args.checkpoint,
        rounds=args.rounds,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Dispatch a subcommand from argv or the process arguments when argv is None."""
    parser = argparse.ArgumentParser(prog="enzymeart", description="Design and evaluate enzyme sequences.")
    commands = parser.add_subparsers(dest="command", required=True)
    design = commands.add_parser("design", help="Generate sequences for one enzyme function.")
    _generation_arguments(design, sequence_length=DESIGN_LENGTH, default_prompt=f"[{DEFAULT_PROMPT}]")
    design.add_argument(
        "--sample-count", type=_positive_int, default=DESIGN_SAMPLES,
        help="Number of sequences to generate (default: %(default)s).",
    )
    design.add_argument(
        "--rounds", type=_positive_int, default=DESIGN_ROUNDS,
        help="Sampling rounds (default: %(default)s).",
    )
    design.add_argument(
        "--output-dir", type=Path, default=Path.cwd(),
        help="Directory for a new designed.fasta (default: current directory).",
    )
    design.set_defaults(handler=_design)

    run = commands.add_parser("run", help="Run the six-stage design and evaluation workflow.")
    _generation_arguments(run, sequence_length=WORKFLOW_LENGTH)
    run.add_argument(
        "--inverse-backend", choices=tuple(INVERSE_BACKENDS), default=DEFAULT_INVERSE_BACKEND,
        help="Inverse folding backend for stage 3 (default: %(default)s).",
    )
    run.add_argument(
        "--substrate", default=DEFAULT_SUBSTRATE,
        help="Substrate used for kcat and Km prediction (default: %(default)s).",
    )
    run.add_argument(
        "--rounds", type=_positive_int,
        help=f"Override both design ({DESIGN_ROUNDS} rounds) and redesign ({REDESIGN_ROUNDS} rounds).",
    )
    run.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Directory for new workflow outputs (default: %(default)s).",
    )
    run.set_defaults(handler=_run)

    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (FileExistsError, FileNotFoundError, NotADirectoryError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    if result is not None and result.summary_path is None:
        parser.exit(1, f"{parser.prog}: workflow ended without a summary in {result.output_dir}.\n")
