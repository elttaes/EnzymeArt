<h1 align="center">EnzymeArt</h1>

<p align="center"><strong>Function-guided enzyme design and computational evaluation</strong></p>

<p align="center">
  <a href="https://colab.research.google.com/drive/1FU_BGcmN15TJR9KUEGIzciv59Oi41iuU?usp=sharing"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://doi.org/10.64898/2026.06.27.735025"><img src="https://img.shields.io/badge/Paper-bioRxiv-8a2635?style=flat-square" alt="Read the EnzymeArt preprint on bioRxiv"></a>
  <a href="https://pytorch.org/get-started/locally/"><img src="https://img.shields.io/badge/Runtime-PyTorch%20CUDA-375da4?style=flat-square&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch CUDA installation guide"></a>
  <a href="https://huggingface.co/biohub/esmfold_v1"><img src="https://img.shields.io/badge/Folding-ESMFold-287465?style=flat-square" alt="Upstream ESMFold model card on Hugging Face"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#full-workflow">Workflow</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://www.rcsb.org/structure/4W6Z"><img src="docs/media/enzymeart-header.webp" alt="A stream of particles merges into the atomic and ribbon views of yeast alcohol dehydrogenase I (PDB 4W6Z, chain A)" width="840"></a>
</p>

## What is EnzymeArt?

EnzymeArt is the research code for *Function-guided design of active enzymes*. It takes a text description of an enzyme function and proposes amino-acid sequences. The full workflow predicts structures, generates sequence variants, and evaluates candidates with kinetic and protein-language-model scores.

The included demonstration uses **alcohol dehydrogenase (ADH)**. Run the standalone example for candidate sequences, or use the full workflow to add structures and scores. The [example guide](examples/README.md) also links to independent `kcat` and `Km` scoring samples.

## Quickstart

### Run in Google Colab

[Open the EnzymeArt notebook](https://colab.research.google.com/drive/1FU_BGcmN15TJR9KUEGIzciv59Oi41iuU?usp=sharing) to explore sequence design, redesign, and evaluation in your browser. The notebook sets up the environment and downloads the required models automatically.

- **Full workflow** — Select a GPU runtime, choose an enzyme or enter a description, and set the substrate. Select **Runtime → Run all** to generate candidates, compare their 3D structures and scores, and export the results as a ZIP file.
- **Example results** — Choose this mode in the first cell to explore six saved candidates without a GPU. Rotate the structures, inspect sequence changes, and compare confidence profiles.

### Run locally

**1. Clone the repository and create an environment.**

```bash
git clone https://github.com/elttaes/EnzymeArt.git
cd EnzymeArt
conda create -n enzymeart python=3.13 -y
conda activate enzymeart
```

**2. Install PyTorch and EnzymeArt.**

The example below uses the CUDA 12.8 wheel for PyTorch 2.8.0. Choose a [PyTorch build](https://pytorch.org/get-started/previous-versions/) that matches your NVIDIA driver. See the [installation guide](docs/installation.md#verified-environment) for the environment used to verify EnzymeArt.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -c 'import torch; print(torch.cuda.is_available())'
```

**3. Download the design checkpoint and run the example.**

[Download the EnzymeArt design checkpoint from Google Drive](https://drive.google.com/file/d/1EkeHBFDzJs9L_RZ-jOm0klJRStZcxJpJ/view?usp=sharing) (1.23 GB). Save it as `checkpoints/enzymeart.ckpt` in the repository root. Both `design` and `run` use this path by default.

Run the built-in alcohol dehydrogenase example.

```bash
enzymeart design --checkpoint checkpoints/enzymeart.ckpt
```

The standalone command writes candidate sequences and design scores to `designed.fasta` in the current directory. If the file already exists, choose another directory with `--output-dir`.

## Full workflow

The full workflow starts a new design in the same environment. The final stage loads and runs third-party Python code for [ProGen2](docs/model-assets.md#progen2-code-and-weights) by default.

```bash
enzymeart run --checkpoint checkpoints/enzymeart.ckpt \
  --inverse-backend proteinmpnn --substrate ethanol
```

| Stage | Model or component | Role |
| --- | --- | --- |
| Design | EnzymeArt with an ESM-2-based sequence model and BiomedBERT | BiomedBERT encodes the description used to condition sequence generation |
| Structure prediction | ESMFold | Predicts structures for generated candidates and variants |
| Inverse folding | ProteinMPNN by default, with ESM-IF1 as an alternative | Proposes sequences from predicted backbones |
| Masked redesign | ESMC-300M and EnzymeArt | ESMC-300M guides masking, and EnzymeArt redesigns the masked positions |
| Kinetic scoring | EnzymeArt-KC and EnzymeArt-KM | Regression heads use ESMC-300M sequence embeddings and BiomedBERT substrate embeddings |
| Sequence scoring | ESMC-300M and ProGen2 | Produce pseudo-perplexity and perplexity scores, respectively |

Design and scoring use Transformers 5.16.1 in the same Python environment. [Kinetic scoring](docs/kinetic-scoring.md)

### Where to find the results

Open `results/summary.json` for the combined results by candidate ID. Each `pdb_path` is relative to the directory containing the summary. Candidate FASTA files are under `results/sequences/`, and predicted structures are under `results/structures/`. If the directory already contains workflow outputs, choose a new one with `--output-dir`. [Output files and fields](docs/workflow.md#where-to-find-the-results)

## Repository layout

| Path | Contents |
| --- | --- |
| [`enzymeart/generation/`](enzymeart/generation) | Function-guided and masked sequence generation |
| [`enzymeart/structures/`](enzymeart/structures) | Structure prediction and inverse folding |
| [`enzymeart/scoring/`](enzymeart/scoring) | Kinetic and language-model scores |
| [`enzymeart/runtime/`](enzymeart/runtime) | Native ESMC model loading and execution |
| [`enzymeart/cli.py`](enzymeart/cli.py) and [`enzymeart/config.py`](enzymeart/config.py) | Command-line interface and defaults |
| [`enzymeart/workflow/`](enzymeart/workflow) | Backend interfaces, stage orchestration and result merging |
| [`enzymeart/io/`](enzymeart/io) | FASTA and JSON files, resource locations and output paths |
| [`enzymeart/resources/`](enzymeart/resources) | Kinetic scoring checkpoints, configuration files, and tokenizers |
| [`enzymeart/_vendor/`](enzymeart/_vendor) | Bundled ProteinMPNN source, weights, and license |
| [`pyproject.toml`](pyproject.toml) | Package metadata, CLI, and dependencies |
| [`examples/`](examples/README.md) | ADH demo and bundled scoring samples |
| [`docs/`](docs/README.md) | Installation, model assets, commands, and results |

## Citation

Hu, M., Wu, L., Yang, Y., Li, F., & Zhu, L. (2026). *Function-guided design of active enzymes*. bioRxiv. [doi:10.64898/2026.06.27.735025](https://doi.org/10.64898/2026.06.27.735025)

```bibtex
@article{hu2026enzymeart,
  title   = {Function-guided design of active enzymes},
  author  = {Hu, Mingyang and Wu, Lunjie and Yang, Yi and Li, Feiran and Zhu, Linchao},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.06.27.735025}
}
```

## Licensing

The repository has no top-level `LICENSE` file for EnzymeArt. The [bundled ProteinMPNN license](enzymeart/_vendor/proteinmpnn/LICENSE) covers ProteinMPNN. Refer to each upstream project for the terms that apply to its code and model weights.

## Upstream projects

- The ESM archive covers ESM-2, ESMFold, and ESM-IF1. [ESM](https://github.com/Biohub/esm-archive)
- ProteinMPNN provides the default inverse-folding backend. The bundled implementation includes its upstream license. [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) · [Bundled license](enzymeart/_vendor/proteinmpnn/LICENSE)
- Biohub ESMC-300M provides the sequence model used during redesign and evaluation. [ESMC-300M model card](https://huggingface.co/biohub/ESMC-300M-hf)
- BiomedBERT provides the text encoders used during design and kinetic scoring. [BiomedBERT model card](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)
- ProGen2 provides the autoregressive language model for perplexity scoring. [Upstream project](https://github.com/salesforce/progen/tree/main/progen2) · [Default model repository](https://huggingface.co/hugohrban/progen2-small)
