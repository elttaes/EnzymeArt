# Examples

## Alcohol dehydrogenase design

EnzymeArt uses an alcohol dehydrogenase (ADH) description when you omit the prompt. Both commands below require your own local design checkpoint. The repository provides no download link for it. [Installation](../docs/installation.md) · [Model assets](../docs/model-assets.md)

Run standalone design with your checkpoint.

```bash
enzymeart design --checkpoint /path/to/last.ckpt
```

The command writes candidates and scores to `designed.fasta` in the current directory. If this file exists, the command stops. Choose another directory with `--output-dir`. [Sequence design](../docs/sequence-design.md)

The full workflow starts a new design in the same Python environment and runs [third-party ProGen2 code](../docs/model-assets.md#progen2-code-and-weights) during scoring.

```bash
enzymeart run --checkpoint /path/to/last.ckpt \
  --inverse-backend proteinmpnn --substrate ethanol
```

The workflow writes its FASTA, PDB, and JSON files under `results/` by default. It stops if the directory already contains expected workflow output files. Use `--output-dir` to select a fresh directory. [Workflow outputs](../docs/workflow.md#where-to-find-the-results)

## Kinetic scoring samples

These examples use the bundled scoring checkpoints independently of the EnzymeArt design checkpoint. The encoders may require a download on first use. [Kinetic scoring commands](../docs/kinetic-scoring.md#run-the-bundled-examples)

- [kcat input](kinetics/kcat.json)
- [Km input](kinetics/km.json)

## ProteinMPNN output examples

The bundled FASTA files show the upstream ProteinMPNN sequence output for two structures. [Structure 1](proteinmpnn/1/seqs/1.fa) · [Structure 2](proteinmpnn/2/seqs/2.fa)
