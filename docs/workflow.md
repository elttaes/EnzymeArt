# Workflow and results

Run all six stages in the environment where you installed EnzymeArt. Before starting, download the [design checkpoint](model-assets.md#enzymeart-design-checkpoint) and review the [ProGen2 code source](model-assets.md#progen2-code-and-weights) used in the final stage.

```bash
enzymeart run --checkpoint checkpoints/enzymeart.ckpt \
  --inverse-backend proteinmpnn --substrate ethanol
```

The command uses the built-in alcohol dehydrogenase prompt. Supply a quoted prompt as the positional argument to use a different description. The workflow starts its own design and writes to `results/` under the current directory by default. It refuses to reuse a directory containing any expected workflow output files. Choose a fresh directory with `--output-dir` for each run. [Installation](installation.md) · [Workflow stages](../README.md#full-workflow)

The default sequence length is 200 residues. The initial design uses 500 rounds and masked redesign uses 100. Setting `--rounds` applies the same count to both stages.

## Where to find the results

A run that completes all stages produces the following files under the default output directory.

```text
results/
├── summary.json
├── kinetics.json
├── perplexity.json
├── sequences/
│   ├── designed.fasta
│   ├── inverse_folded.fasta
│   └── redesigned.fasta
└── structures/
    ├── design/
    ├── inverse/
    └── masked/
```

Each JSON file contains an array of records. Match records across files by candidate `id`. IDs combine the source (`design`, `inverse`, or `masked`) with a zero-based FASTA record index. The `header` field records the original FASTA header.

Resolve each `pdb_path` in `summary.json` relative to the workflow output directory. For example, `structures/design/1.pdb` refers to `results/structures/design/1.pdb` with the default settings. Keep the directory layout intact when moving the results.

| File | Fields |
| --- | --- |
| `summary.json` | Candidate ID, source, header, and substrate. Available scores are included alongside `pdb_path`, `pdb_index`, `mean_plddt`, and `ptm` for candidates with a predicted structure. |
| `kinetics.json` | Candidate ID, source, header, substrate, `kcat_prediction`, and `km_prediction`. The two predictions are normalized scores. Missing predictions are stored as `null` without dropping the other score. |
| `perplexity.json` | Candidate ID, source, header, `pppl` (ESMC pseudo-perplexity), and `ppl` (ProGen2 perplexity). If one scorer fails, its field is `null`. |

Use `sequences/designed.fasta` for the original EnzymeArt candidates and the other FASTA files for inverse-folded and redesigned variants. Each corresponding structure subdirectory contains numbered PDB files. Standalone `enzymeart design` writes only `designed.fasta` in its output directory. Experimental measurements are reported in the preprint. [Sequence design](sequence-design.md) · [Preprint](https://doi.org/10.64898/2026.06.27.735025)

## If a stage fails

`enzymeart run` exits with a nonzero status if the current run produces no summary. Check the last stage printed to the terminal. Files from completed stages remain available. Choose a new output directory for a retry.

A run with a partial summary exits successfully and reports how many candidates lack each score. Missing scores appear as `null`. If neither language-model scorer returns records, the workflow skips `perplexity.json` and sets both `pppl` and `ppl` to `null` in the summary.

## Use a different backend from Python

When passing `backends` to `run_workflow()`, omit both `checkpoint` and `inverse_backend`. Set those options on `default_backends()` when constructing the backend collection.

Relative PDB paths from a custom structure backend and in the summary use the workflow's `output_dir` as their base. If a backend writes structures outside this directory, preserve their relative location when moving the results.

Structure records must identify the input with its zero-based `sequence_index` or, when the index is absent, its full candidate ID in `sequence_id`. Scoring backends must return the original candidate `id` with each score. The workflow rejects duplicate IDs, unknown IDs, and records assigned to the wrong source.

`default_backends()` returns a `WorkflowBackends` object with the default callables for each stage. Use `dataclasses.replace` to swap one callable. Here the inverse-folding stage wraps the bundled ProteinMPNN backend to supply a seed. The replacement receives the PDB paths and the output FASTA path, writes the sequences to that file, and returns its path.

```python
from dataclasses import replace
from pathlib import Path

from enzymeart.structures.protein_mpnn import inverse_fold_structures
from enzymeart.workflow import default_backends, run_workflow


def inverse_fold_with_seed(pdb_paths, *, output_fasta):
    return inverse_fold_structures(pdb_paths, output_fasta=output_fasta, seed=42)


backends = replace(
    default_backends(checkpoint=Path("checkpoints/enzymeart.ckpt")),
    inverse_fold_structures=inverse_fold_with_seed,
)
result = run_workflow(backends=backends, output_dir=Path("results/adh"))
print(result.summary_path)
```

`run_workflow()` returns a `WorkflowResult` with the output directory, the summary path when a summary was written, and any stage warnings. The [backend interfaces](../enzymeart/workflow/interfaces.py) define the callable signatures and the [runner](../enzymeart/workflow/runner.py) coordinates the stages.
