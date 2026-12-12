"""Predict normalized kcat and Km scores for protein–substrate pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

import torch

from ..config import DEFAULT_SUBSTRATE
from ..io.paths import RESOURCES
from ..runtime.esmc import MODEL_ID, run_esmc


SUBSTRATE_MODEL_ID = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
SEQUENCE_EMBEDDING_SIZE = 960
CHECKPOINT_DIR = RESOURCES / "kinetics"


class KcatRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.regression_head = torch.nn.Sequential(
            torch.nn.Linear(SEQUENCE_EMBEDDING_SIZE + 768, 1024),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(1024, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(512, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 1),
        )

    def forward(self, seq_emb, smile_emb):
        combined_emb = torch.cat([seq_emb, smile_emb], dim=2)
        return self.regression_head(combined_emb).squeeze()



class KmRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.regression_head = torch.nn.Sequential(
            torch.nn.Linear(SEQUENCE_EMBEDDING_SIZE + 768, 1024),
            torch.nn.BatchNorm1d(1024),
            torch.nn.GELU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(1024, 512),
            torch.nn.BatchNorm1d(512),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(512, 256),
            torch.nn.BatchNorm1d(256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(256, 1),
        )

    def forward(self, seq_emb, smile_emb):
        if seq_emb.dim() == 3:
            seq_emb = seq_emb.squeeze(1)
        if smile_emb.dim() == 3:
            smile_emb = smile_emb.squeeze(1)
        combined_emb = torch.cat([seq_emb, smile_emb], dim=1)
        return self.regression_head(combined_emb).squeeze()


def _load_substrate_encoder(device, model_dir):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForMaskedLM.from_pretrained(
        model_dir,
        output_hidden_states=True,
    ).to(device).eval()
    return tokenizer, model


def _load_regressor(regressor_class, checkpoint_path, device):
    model = regressor_class().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def _predict_with_embedding(embedding, substrate, substrate_encoder, regressor, device):
    sequence_embedding = torch.as_tensor(embedding, dtype=torch.float32, device=device)
    if sequence_embedding.shape != (SEQUENCE_EMBEDDING_SIZE,):
        raise ValueError(
            f"Expected a {SEQUENCE_EMBEDDING_SIZE}-element ESMC embedding, "
            f"got shape {tuple(sequence_embedding.shape)}."
        )

    sequence_embedding = sequence_embedding.unsqueeze(0)
    tokenizer, model = substrate_encoder
    substrate_batch = tokenizer(substrate.strip().lower(), return_tensors="pt")
    substrate_batch = {name: value.to(device) for name, value in substrate_batch.items()}
    with torch.no_grad():
        hidden_states = model(**substrate_batch).hidden_states
        substrate_embedding = hidden_states[-1].mean(1)
        if isinstance(regressor, KcatRegressor):
            sequence_embedding = sequence_embedding.unsqueeze(0)
            substrate_embedding = substrate_embedding.unsqueeze(0)
        substrate_embedding = substrate_embedding.to(dtype=torch.float32)
        return regressor(sequence_embedding, substrate_embedding).squeeze().item()


def _predict(
    metric,
    samples,
    substrate,
    *,
    ckpt_path,
    seq_model_dir,
    substrate_model_dir,
    default_ids=True,
):
    results = []
    for index, sample in enumerate(samples):
        sequence = sample.get("sequence")
        if not sequence:
            raise ValueError(f"Sample {index} is missing 'sequence'.")
        record = {"sequence": sequence, "substrate": sample.get("substrate") or substrate}
        if default_ids or "id" in sample:
            record["id"] = sample.get("id", index)
        results.append(record)

    if not results:
        return results

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sequences = [record["sequence"].strip() for record in results]
    embeddings = run_esmc("embed", sequences, model_path=seq_model_dir, device=device)
    substrate_encoder = _load_substrate_encoder(device, substrate_model_dir)
    regressor = _load_regressor(
        KcatRegressor if metric == "kcat" else KmRegressor,
        Path(ckpt_path) if ckpt_path is not None else CHECKPOINT_DIR / f"{metric}.ckpt",
        device,
    )
    if len(embeddings) != len(results):
        raise ValueError("ESMC returned a different number of embeddings than sequences.")
    for record, embedding in zip(results, embeddings):
        record["prediction"] = _predict_with_embedding(
            embedding, record["substrate"], substrate_encoder, regressor, device
        )
    return results


def predict_kcat(
    samples: Iterable[Mapping[str, str]],
    substrate: str = DEFAULT_SUBSTRATE,
    *,
    ckpt_path: Path | str | None = None,
    seq_model_dir: str = MODEL_ID,
    substrate_model_dir: str = SUBSTRATE_MODEL_ID,
):
    """Return normalized kcat predictions in input order.

    Each sample requires a sequence and may override the default substrate.
    The result includes the sample ID or its zero-based index if omitted.
    """
    return _predict(
        "kcat",
        samples,
        substrate,
        ckpt_path=ckpt_path,
        seq_model_dir=seq_model_dir,
        substrate_model_dir=substrate_model_dir,
    )


def predict_km(
    samples: Iterable[Mapping[str, str]],
    substrate: str = DEFAULT_SUBSTRATE,
    *,
    ckpt_path: Path | str | None = None,
    seq_model_dir: str = MODEL_ID,
    substrate_model_dir: str = SUBSTRATE_MODEL_ID,
):
    """Return normalized Km predictions in input order.

    Each sample requires a sequence and may override the default substrate.
    The result includes an ID only when the sample supplies one.
    """
    return _predict(
        "km",
        samples,
        substrate,
        ckpt_path=ckpt_path,
        seq_model_dir=seq_model_dir,
        substrate_model_dir=substrate_model_dir,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metric", choices=("kcat", "km"))
    parser.add_argument("--sequence", help="Protein amino-acid sequence.")
    parser.add_argument("--substrate", default=DEFAULT_SUBSTRATE, help="Default substrate for input samples.")
    parser.add_argument("--json", type=Path, help="JSON list of sequence and substrate records.")
    parser.add_argument("--ckpt", type=Path, help="Regression checkpoint path. Defaults to the bundled weights.")
    parser.add_argument("--seq-model", default=MODEL_ID, help="ESMC model ID or local directory.")
    parser.add_argument(
        "--substrate-model", default=SUBSTRATE_MODEL_ID, help="BiomedBERT model ID or local directory."
    )
    args = parser.parse_args()
    if not args.json and not args.sequence:
        parser.error("Provide either --sequence or --json.")

    if args.json:
        with args.json.open(encoding="utf-8") as handle:
            samples = json.load(handle)
        if not isinstance(samples, list):
            raise SystemExit(f"JSON at {args.json} must contain a list of samples.")
    else:
        samples = [{"sequence": args.sequence, "substrate": args.substrate}]

    results = _predict(
        args.metric,
        samples,
        args.substrate,
        ckpt_path=args.ckpt,
        seq_model_dir=args.seq_model,
        substrate_model_dir=args.substrate_model,
        default_ids=False,
    )
    if args.json:
        for index, record in enumerate(results):
            print(f"[{record.get('id', index)}] substrate '{record['substrate']}': {record['prediction']:.4f}")
    else:
        label = "kcat" if args.metric == "kcat" else "Km"
        print(f"Predicted normalized {label} for substrate '{args.substrate}': {results[0]['prediction']:.4f}")


if __name__ == "__main__":
    main()
