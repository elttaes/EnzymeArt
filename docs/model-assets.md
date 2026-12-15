# Model assets

## EnzymeArt design checkpoint

[Download the EnzymeArt design checkpoint](https://drive.google.com/file/d/1EkeHBFDzJs9L_RZ-jOm0klJRStZcxJpJ/view?usp=sharing) (1.23 GB) and save it as `checkpoints/enzymeart.ckpt`. Both `design` and `run` look for this path relative to the current directory. Use `--checkpoint` to select a different location.

The full workflow uses the same checkpoint for initial design and masked redesign. The [Colab notebook](https://colab.research.google.com/drive/1FU_BGcmN15TJR9KUEGIzciv59Oi41iuU?usp=sharing) downloads and verifies the checkpoint automatically.

**SHA-256**

```text
f4a372db5cb70e397f36d7717405c62b01b2538f1b493f1156dfbf89a6aa7b11
```

## Asset inventory

| Asset | Availability | Used by |
| --- | --- | --- |
| EnzymeArt checkpoint | [Google Drive](https://drive.google.com/file/d/1EkeHBFDzJs9L_RZ-jOm0klJRStZcxJpJ/view?usp=sharing) | Design and masked redesign |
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
