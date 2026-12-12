# Installation

EnzymeArt uses one Python environment for design, structure prediction, and scoring. The [package metadata](../pyproject.toml) specifies Python 3.10 or newer and PyTorch 2.6 or newer. For GPU runs, choose a CUDA-enabled PyTorch build that matches your NVIDIA driver. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

With your PyTorch build installed, run this command from the repository root.

```bash
python -m pip install -e .
```

The package installs Transformers 5.16.1 for both EnzymeArt generation and native ESMC support. You supply the [design checkpoint](model-assets.md#enzymeart-design-checkpoint). Other pretrained models may download on first use. The full workflow also executes [ProGen2 model code](model-assets.md#progen2-code-and-weights).

## Verified environment

EnzymeArt was verified with Python 3.13, PyTorch 2.11.0+cu128, Transformers 5.16.1, and an NVIDIA RTX 4090. The [quickstart](../README.md#quickstart) uses PyTorch 2.8.0 as an installation example.

## Optional ESM-IF1 backend

The default ProteinMPNN backend comes with the package. For `--inverse-backend esmif`, install `fair-esm`, `biotite`, `scipy`, `torch-geometric`, and `torch-scatter` for your Python environment. Choose PyTorch Geometric extensions that match your PyTorch and CUDA versions. [Structure backend commands](structure-backends.md)

## Check the commands

Command help is available before the checkpoints and model caches are ready.

```bash
enzymeart design --help
enzymeart run --help
python -m enzymeart.scoring.kinetics --help
python -m enzymeart.scoring.esmc_pseudo_perplexity --help
```
