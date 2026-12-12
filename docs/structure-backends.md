# Structure backends

Run these commands from the project root. The examples use a separate `standalone/` directory to keep their outputs apart from full workflow results. Replace `target.pdb` with your own structure file. See [Installation](installation.md) for dependencies and [Model assets](model-assets.md) for weights.

## ESMFold

This example reads `designed.fasta` from the [standalone design command](sequence-design.md). The [full workflow](workflow.md) stores its own input under `results/sequences/designed.fasta`.

```bash
python -m enzymeart.structures.folding designed.fasta \
  --output-dir standalone/structures/design
```

ESMFold writes numbered PDB files. The Python API `enzymeart.structures.folding.predict_structures(fasta_path=..., output_dir=...)` returns one record per PDB, with its path, source sequence index, FASTA header, mean pLDDT and pTM. The backend defaults to the first CUDA device visible to PyTorch when available. Use `--device` for an explicit device, `--model-dir` for a local checkpoint or model ID, and `--chunk-size` to control trunk chunking.

## ESM-IF1

```bash
python -m enzymeart.structures.esm_if target.pdb \
  --chain-ids A --samples 5 --temperature 0.8 \
  --save-to standalone/sequences/target_samples.txt --seed 42
```

The CLI reads a PDB or mmCIF file and prints its native and sampled sequences. `--save-to` saves the formatted sample blocks. Supply comma-separated chain IDs to sample each requested chain in the context of the selected chains. The default device is CPU. Use `--device cuda` to select CUDA.

The Python API `enzymeart.structures.esm_if.inverse_fold_structures(pdb_paths, output_fasta=...)` accepts multiple structures and writes FASTA records named `<stem>_s<sample>_chain<chain>`.

## ProteinMPNN

```bash
python -m enzymeart.structures.protein_mpnn target.pdb \
  --chain-ids A --samples 5 --temperature 0.1 \
  --output-fasta standalone/sequences/target_mpnn.fasta
```

The CLI and `enzymeart.structures.protein_mpnn.inverse_fold_structures(pdb_paths, output_fasta=...)` write sampled FASTA records named `<stem>_mpnn_s<sample>`. The vendored runner uses CUDA when available and defaults to the supplied `v_48_020` weights. The `--model-name`, `--use-soluble-model` and `--ca-only` options require the corresponding weights in the upstream model directories. Example upstream output is under [examples/proteinmpnn](../examples/proteinmpnn).
