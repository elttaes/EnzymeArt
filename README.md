<h1 align="center">EnzymeArt</h1>

<p align="center"><strong>Function-guided design of active enzymes</strong></p>

<p align="center">
  <a href="https://doi.org/10.64898/2026.06.27.735025"><img src="https://img.shields.io/badge/Paper-bioRxiv-8a2635?style=flat-square" alt="Read the bioRxiv preprint"></a>
  <a href="https://colab.research.google.com/drive/1FU_BGcmN15TJR9KUEGIzciv59Oi41iuU?usp=sharing"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://drive.google.com/file/d/1EkeHBFDzJs9L_RZ-jOm0klJRStZcxJpJ/view?usp=sharing"><img src="https://img.shields.io/badge/Model%20weights-1.23%20GB-287465?style=flat-square" alt="Download EnzymeArt model weights (1.23 GB)"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Documentation-375da4?style=flat-square" alt="Read the documentation"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#full-workflow">Full workflow</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://www.rcsb.org/structure/4W6Z"><img src="docs/media/enzymeart-header.webp" alt="A stream of particles merges into the atomic and ribbon views of yeast alcohol dehydrogenase I (PDB 4W6Z, chain A)" width="840"></a>
</p>

**EnzymeArt** generates amino acid sequences from a description of the desired enzyme function. It uses predicted structures and sequence context to propose variants, then scores candidates for a chosen substrate.

We tested designs for alcohol dehydrogenase, malate dehydrogenase, and triacylglycerol lipase. In the crude lysate assays reported in [our preprint](https://doi.org/10.64898/2026.06.27.735025), **57 of 60 synthesized designs** showed activity above matched background controls.

## Quickstart

### Google Colab

[Open EnzymeArt in Colab](https://colab.research.google.com/drive/1FU_BGcmN15TJR9KUEGIzciv59Oi41iuU?usp=sharing) and choose a mode in the first cell. The notebook handles installation and model downloads.

- Select **Example results** to compare six saved candidates and rotate their 3D structures without a GPU.
- For **Full workflow**, select a GPU runtime, choose an enzyme or enter a description, and set the substrate. Select **Runtime → Run all** to generate candidates and export the results as a ZIP file.

### Local installation

We tested EnzymeArt with Python 3.13, PyTorch 2.11.0, and CUDA 12.8. For other systems, select a [compatible PyTorch build](https://pytorch.org/get-started/previous-versions/).

```bash
git clone https://github.com/elttaes/EnzymeArt.git
cd EnzymeArt
conda create -n enzymeart python=3.13 -y
conda activate enzymeart
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
```

[Download the design checkpoint](https://drive.google.com/file/d/1EkeHBFDzJs9L_RZ-jOm0klJRStZcxJpJ/view?usp=sharing) (1.23 GB) and save it as `checkpoints/enzymeart.ckpt` in the repository. Both commands below use this path by default. See [model assets](docs/model-assets.md) for the checksum and additional downloads.

### Sequence design

Generate four candidate sequences for the built-in alcohol dehydrogenase (ADH) example.

```bash
enzymeart design
```

The command writes `designed.fasta` in the current directory. Each FASTA header contains the mean token score.

## Full workflow

Run design, redesign, and evaluation together for ADH with ethanol as the substrate. This command starts a new design and runs [third-party model code](docs/model-assets.md#progen2-code-and-weights) during scoring.

```bash
enzymeart run --substrate ethanol
```

Each of the two initial designs produces two variants. **Inverse folding** proposes a sequence for the predicted backbone. **Masked redesign** revises selected positions in the original sequence.

Open `results/summary.json` to compare structure confidence, normalized kinetic scores, and sequence perplexity across all six candidates. Find FASTA files in `results/sequences/` and PDB files in `results/structures/`. Use a fresh `--output-dir` for each run. [Output files and fields](docs/workflow.md#where-to-find-the-results)

## Examples

In Colab, select **Example results** and set `design_index` to `1` to overlay the two variants on their parent. These 24-residue examples show how to compare sequence changes and structure confidence. The demo includes no experimental activity data.

| Candidate | Source | Positions changed from parent | Mean pLDDT (0–100) |
| --- | --- | ---: | ---: |
| `design_1` | Original design | — | 56.9 |
| `inverse_1` | Inverse folding | 20 of 24 | 71.7 |
| `masked_1` | Masked redesign | 3 of 24 | 56.3 |

The [example files](examples/README.md) also include inputs for standalone *k*<sub>cat</sub> and *K*<sub>m</sub> scoring and sample ProteinMPNN outputs.

## Documentation

[Installation](docs/installation.md) · [Model assets](docs/model-assets.md) · [Sequence design](docs/sequence-design.md) · [Structure backends](docs/structure-backends.md) · [Kinetic scoring](docs/kinetic-scoring.md) · [Workflow and Python API](docs/workflow.md)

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

## Acknowledgements

EnzymeArt builds on [ESM](https://github.com/Biohub/esm-archive), [ESMC](https://huggingface.co/biohub/ESMC-300M-hf), [BiomedBERT](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext), [ProteinMPNN](https://github.com/dauparas/ProteinMPNN), and [ProGen2](https://github.com/salesforce/progen/tree/main/progen2).

## License

The bundled [MIT license](enzymeart/_vendor/proteinmpnn/LICENSE) applies to ProteinMPNN. EnzymeArt has no separate license for its own code or weights.
