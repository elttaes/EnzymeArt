# EnzymeArt sequence design

Follow the [installation guide](installation.md) to install CUDA-enabled PyTorch and EnzymeArt. Download the [design checkpoint](model-assets.md#enzymeart-design-checkpoint) and save it as `checkpoints/enzymeart.ckpt`.

Run the alcohol dehydrogenase example with your checkpoint.

```bash
enzymeart design --checkpoint checkpoints/enzymeart.ckpt
```

The command writes four sequences and their scores to `designed.fasta` in the current directory. It refuses to overwrite an existing `designed.fasta`. Choose another directory with `--output-dir`.

The defaults are 300 residues per sequence, four samples, and 500 rounds. Set `--sequence-length`, `--sample-count`, and `--rounds` to change them. Pass a quoted functional description as the positional argument to supply your own prompt. The [full workflow](workflow.md) starts its own design and writes a separate `results/sequences/designed.fasta` by default.
