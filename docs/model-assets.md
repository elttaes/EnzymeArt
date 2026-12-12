# Model assets

## EnzymeArt design checkpoint

You must provide your own EnzymeArt design checkpoint. This repository does not include the file or provide a download link. Pass the path to your local file with `--checkpoint`.

```bash
enzymeart design --checkpoint /path/to/last.ckpt
```

When the flag is omitted, both `design` and `run` look for `checkpoints/enzymeart.ckpt` in the current directory. The workflow uses the same checkpoint for initial design and masked redesign.

## Asset inventory

| Asset | Availability | Used by |
| --- | --- | --- |
| EnzymeArt checkpoint | User-provided local file | Design and masked redesign |
| ESM-2 configuration and tokenizer | Included in [`enzymeart/resources/esm2_t30_150M_UR50D/`](../enzymeart/resources/esm2_t30_150M_UR50D) | Design |
| BiomedBERT configuration and tokenizer | Included in [`enzymeart/resources/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext/`](../enzymeart/resources/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext). Pretrained weights are loaded from Hugging Face or its cache. | Text encoding for design and kinetic scoring |
| ProteinMPNN `v_48_020.pt` | Included in [`vanilla_model_weights/`](../enzymeart/_vendor/proteinmpnn/vanilla_model_weights) | Default inverse-folding backend |
| EnzymeArt-KC and EnzymeArt-KM checkpoints | Included in [`enzymeart/resources/kinetics/`](../enzymeart/resources/kinetics) | Kinetic scoring |
| [ESMC-300M](https://huggingface.co/biohub/ESMC-300M-hf) | `biohub/ESMC-300M-hf`, loaded from Hugging Face or its cache | Mask guidance, pseudo-perplexity, and kinetic sequence embeddings |
| ESMFold | Loaded from the pretrained model source or the configured cache | Structure prediction |
| [ProGen2](#progen2-code-and-weights) | [`hugohrban/progen2-small`](https://huggingface.co/hugohrban/progen2-small) by default, including Python code | Perplexity |
| ESM-IF1 | Loaded when first using `--inverse-backend esmif` | Optional inverse-folding backend |

The first use of a pretrained model may need network access to populate its cache.

## ProGen2 code and weights

The full workflow loads ProGen2 with `trust_remote_code=True`. This allows Python code from the model repository to run in your environment. The default source has no pinned revision. To use a local copy you have reviewed, set `ENZYMEART_PROGEN2_MODEL` to its directory before starting EnzymeArt. The loader can also execute model code from local directories.
