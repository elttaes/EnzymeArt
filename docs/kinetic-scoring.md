# Kinetic scoring

EnzymeArt predicts normalized `kcat` and `Km` scores for protein–substrate pairs. Both predictors use `biohub/ESMC-300M-hf` to encode the sequence and `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` to encode the substrate. Run scoring in the same Python environment used for design. Both encoder arguments accept a local model directory. [ESMC-300M model card](https://huggingface.co/biohub/ESMC-300M-hf)

ESMC-300M supplies the 960-dimensional sequence input expected by the bundled regression heads. The heads were trained with a different encoder runtime, so agreement with the original predictions is unverified.

## Run the bundled examples

From the repository root, pass the corresponding input file. The CLI selects the bundled checkpoint for the requested metric.

```bash
python -m enzymeart.scoring.kinetics kcat \
  --json examples/kinetics/kcat.json

python -m enzymeart.scoring.kinetics km \
  --json examples/kinetics/km.json
```

Each record in the [kcat](../examples/kinetics/kcat.json) and [Km](../examples/kinetics/km.json) examples supplies a `sequence` and can include an `id` and a `substrate`. The CLI prints one normalized score per record. If a record omits its substrate, the CLI uses the value passed to `--substrate`, which defaults to ethanol. Use `--sequence` for a single input. Pass `--ckpt` to override the regression checkpoint, `--seq-model` to select the sequence encoder, or `--substrate-model` to select the substrate encoder.

Import `predict_kcat` and `predict_km` from `enzymeart.scoring.kinetics` for Python calls. Each predictor uses its bundled checkpoint by default and returns the input sequence, resolved substrate, ID, and normalized prediction for each record.

## Bundled checkpoints

| Predictor | Checkpoint |
| --- | --- |
| kcat | [kcat.ckpt](../enzymeart/resources/kinetics/kcat.ckpt) |
| Km | [km.ckpt](../enzymeart/resources/kinetics/km.ckpt) |
