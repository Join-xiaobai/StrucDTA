import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["davis", "kiba"], required=True)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument(
        "--feature-root",
        default=str(Path(__file__).resolve().parents[3] / "data" / "baseline_features"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--drug-batch-size", type=int, default=32)
    parser.add_argument("--protein-batch-size", type=int, default=1)
    parser.add_argument("--drug-length", type=int, default=256)
    parser.add_argument("--protein-length", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def unique_entities(frame, id_column, value_column, limit):
    entities = (
        frame[[id_column, value_column]]
        .assign(**{id_column: frame[id_column].astype(str)})
        .drop_duplicates(id_column, keep="first")
    )
    if limit > 0:
        entities = entities.iloc[:limit]
    return entities[id_column].tolist(), entities[value_column].astype(str).tolist()


def encode_entities(
    identifiers,
    texts,
    model_path,
    output_features,
    output_masks,
    max_length,
    batch_size,
    device,
):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    hidden_size = int(model.config.hidden_size)
    features = np.lib.format.open_memmap(
        output_features,
        mode="w+",
        dtype=np.float32,
        shape=(len(identifiers), max_length, hidden_size),
    )
    masks = np.lib.format.open_memmap(
        output_masks,
        mode="w+",
        dtype=np.uint8,
        shape=(len(identifiers), max_length),
    )
    features[:] = 0
    masks[:] = 0
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            stop = min(start + batch_size, len(texts))
            batch = tokenizer(
                texts[start:stop],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
                return_token_type_ids=False,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state
            length = hidden.shape[1]
            features[start:stop, :length] = hidden.detach().cpu().float().numpy()
            masks[start:stop, :length] = (
                batch["attention_mask"].detach().cpu().to(torch.uint8).numpy()
            )
            print(f"{Path(model_path).name}: {stop}/{len(texts)}", flush=True)
    features.flush()
    masks.flush()
    del features, masks, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hidden_size


def main():
    args = parse_args()
    project_root = Path(args.project_root)
    output_dir = Path(args.feature_root) / args.dataset / "cs_dta"
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") == "ok" and not args.limit:
            print(json.dumps({"status": "skipped_complete", "path": str(output_dir)}))
            return

    frame = pd.read_csv(
        project_root / "data_preprocessing" / args.dataset / "dta_features.csv"
    )
    drug_ids, smiles = unique_entities(frame, "drug_id", "smiles", args.limit)
    protein_ids, sequences = unique_entities(
        frame, "protein_id", "sequence", args.limit
    )
    model_root = project_root / "data_preprocessing" / "models"
    drug_hidden = encode_entities(
        drug_ids,
        smiles,
        model_root / "chemberta",
        output_dir / "drug_features.npy",
        output_dir / "drug_masks.npy",
        args.drug_length,
        args.drug_batch_size,
        args.device,
    )
    protein_hidden = encode_entities(
        protein_ids,
        sequences,
        model_root / "esm2_t33_650M_UR50D",
        output_dir / "protein_features.npy",
        output_dir / "protein_masks.npy",
        args.protein_length,
        args.protein_batch_size,
        args.device,
    )
    metadata = {
        "status": "ok" if not args.limit else "smoke",
        "dataset": args.dataset,
        "drug_index": {identifier: index for index, identifier in enumerate(drug_ids)},
        "protein_index": {
            identifier: index for index, identifier in enumerate(protein_ids)
        },
        "drug_hidden_size": drug_hidden,
        "protein_hidden_size": protein_hidden,
        "drug_length": args.drug_length,
        "protein_length": args.protein_length,
        "feature_dtype": "float32",
        "model_paths": {
            "drug": str(model_root / "chemberta"),
            "protein": str(model_root / "esm2_t33_650M_UR50D"),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"status": metadata["status"], "path": str(output_dir)}))


if __name__ == "__main__":
    main()
