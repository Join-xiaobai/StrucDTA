import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from data import (  # noqa: E402
    DRUG_TOKEN,
    PROTEIN_TOKEN,
    ColdDTADataset,
    CSDTAFeatureDataset,
    EmbeddingDataset,
    GraphDataset,
    PointCloudDataset,
    SequenceDataset,
    WideDTADataset,
    colddta_collate,
    graph_collate,
    make_ngram_vocabulary,
)
from models import (  # noqa: E402
    DeepDTA,
    EmbeddingFusionControl,
    GraphDTAGIN,
    HiFDTA,
    MolTransDTA,
    VirtualNodeGraphDTA,
    WideDTA,
)
from official_models import CSDTA, ColdDTA  # noqa: E402
from protocol import (  # noqa: E402
    FoldPreprocessor,
    load_outer_split,
    make_inner_folds,
    regression_metrics,
    set_seed,
)


STRUCDTA_VARIANTS = {
    "strucdta",
    "no_3d_structure",
    "no_point_cloud",
    "no_cross_attention",
    "no_geo",
    "no_rank_loss",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["davis", "kiba"], required=True)
    parser.add_argument("--split", choices=["warm", "drug_cold", "target_cold"], required=True)
    parser.add_argument(
        "--model",
        choices=[
            "strucdta",
            "no_3d_structure",
            "no_point_cloud",
            "no_cross_attention",
            "no_geo",
            "no_rank_loss",
            "embedding_fusion",
            "deepdta",
            "graphdta_gin",
            "widedta",
            "hif_dta",
            "vidta",
            "moltrans",
        ],
        required=True,
    )
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument(
        "--feature-root",
        default=str(PROJECT_ROOT / "data" / "baseline_features"),
    )
    parser.add_argument("--mfr-root", default="")
    parser.add_argument("--manifest-root", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def resolve_defaults(args):
    if args.batch_size <= 0:
        args.batch_size = 64 if args.model in STRUCDTA_VARIANTS else 128
    if args.lr <= 0:
        if args.model in STRUCDTA_VARIANTS:
            args.lr = 1e-4
        elif args.model == "graphdta_gin":
            args.lr = 5e-4
        elif args.model == "vidta":
            args.lr = 5e-4
        elif args.model == "moltrans":
            args.lr = 5e-4
        elif args.model == "cs_dta":
            args.lr = 2e-4
        else:
            args.lr = 1e-3
    if args.smoke:
        args.epochs = 1
        args.patience = 1
        args.num_workers = 0
        args.batch_size = min(args.batch_size, 4)
    return args


def jsonable(value):
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def focal_ranknet_loss(prediction, target, gamma=2.0, max_pairs=1024):
    prediction = prediction.view(-1)
    target = target.view(-1)
    if prediction.numel() < 2:
        return prediction.new_tensor(0.0)
    pred_diff = prediction.unsqueeze(1) - prediction.unsqueeze(0)
    true_diff = target.unsqueeze(1) - target.unsqueeze(0)
    mask = true_diff != 0
    if not mask.any():
        return prediction.new_tensor(0.0)
    labels = (true_diff > 0).float()
    pred_diff = torch.clamp(pred_diff, -10.0, 10.0)
    probabilities = torch.sigmoid(pred_diff)
    raw_loss = F.binary_cross_entropy_with_logits(pred_diff, labels, reduction="none")
    with torch.no_grad():
        weights = torch.abs(labels - probabilities).pow(gamma)
    losses = (weights * raw_loss)[mask]
    if losses.numel() > max_pairs:
        losses = torch.topk(losses, k=max_pairs, sorted=False).values
    return losses.mean()


def load_raw_arrays(frame):
    drug_columns = sorted(
        [column for column in frame.columns if column.startswith("emb_drug_")],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    protein_columns = sorted(
        [column for column in frame.columns if column.startswith("emb_target_")],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    excluded = {
        "drug_id",
        "protein_id",
        "smiles",
        "sequence",
        "affinity",
        *drug_columns,
        *protein_columns,
    }
    geo_columns = [
        column
        for column in frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]
    return (
        frame[drug_columns].to_numpy(dtype=np.float32),
        frame[protein_columns].to_numpy(dtype=np.float32),
        frame[geo_columns].to_numpy(dtype=np.float32),
        frame["affinity"].to_numpy(dtype=np.float32),
        geo_columns,
    )


def build_dataset(
    model_name,
    indices,
    frame,
    arrays,
    point_cloud_dir,
    feature_root,
    wide_vocabs,
    dataset_name,
):
    if model_name == "embedding_fusion":
        return EmbeddingDataset(
            indices, arrays.drug_embeddings, arrays.protein_embeddings, arrays.labels
        ), None
    if model_name == "deepdta":
        return SequenceDataset(
            indices,
            frame["smiles"].astype(str).to_numpy(),
            frame["sequence"].astype(str).to_numpy(),
            arrays.labels,
        ), None
    if model_name in {"widedta", "hif_dta", "moltrans"}:
        return WideDTADataset(
            indices,
            frame["smiles"].astype(str).to_numpy(),
            frame["sequence"].astype(str).to_numpy(),
            arrays.labels,
            wide_vocabs,
        ), None
    if model_name == "graphdta_gin":
        return GraphDataset(
            indices,
            frame["smiles"].astype(str).to_numpy(),
            frame["sequence"].astype(str).to_numpy(),
            arrays.labels,
        ), graph_collate
    if model_name == "vidta":
        return GraphDataset(
            indices,
            frame["smiles"].astype(str).to_numpy(),
            frame["sequence"].astype(str).to_numpy(),
            arrays.labels,
        ), graph_collate
    if model_name == "colddta":
        return ColdDTADataset(
            indices,
            frame["smiles"].astype(str).to_numpy(),
            frame["sequence"].astype(str).to_numpy(),
            arrays.labels,
        ), colddta_collate
    if model_name == "cs_dta":
        feature_dir = Path(feature_root) / dataset_name / "cs_dta"
        return CSDTAFeatureDataset(
            indices,
            frame["drug_id"].astype(str).to_numpy(),
            frame["protein_id"].astype(str).to_numpy(),
            arrays.labels,
            feature_dir,
        ), None
    return PointCloudDataset(
        indices,
        frame["drug_id"].astype(str).to_numpy(),
        frame["protein_id"].astype(str).to_numpy(),
        point_cloud_dir,
        arrays.drug_embeddings,
        arrays.protein_embeddings,
        arrays.geometric_features,
        arrays.labels,
    ), None


def make_model(model_name, arrays, device, wide_vocabs):
    if model_name == "embedding_fusion":
        return EmbeddingFusionControl(
            arrays.drug_embeddings.shape[1], arrays.protein_embeddings.shape[1]
        ).to(device)
    if model_name == "deepdta":
        return DeepDTA(len(DRUG_TOKEN) + 1, len(PROTEIN_TOKEN) + 1).to(device)
    if model_name == "widedta":
        return WideDTA(
            len(DRUG_TOKEN) + 1,
            len(PROTEIN_TOKEN) + 1,
            len(wide_vocabs["drug_ngram"]) + 1,
            len(wide_vocabs["protein_ngram"]) + 1,
        ).to(device)
    if model_name == "hif_dta":
        return HiFDTA(
            len(DRUG_TOKEN) + 1,
            len(PROTEIN_TOKEN) + 1,
            len(wide_vocabs["drug_ngram"]) + 1,
            len(wide_vocabs["protein_ngram"]) + 1,
        ).to(device)
    if model_name == "moltrans":
        return MolTransDTA(
            len(DRUG_TOKEN) + 1,
            len(PROTEIN_TOKEN) + 1,
            len(wide_vocabs["drug_ngram"]) + 1,
            len(wide_vocabs["protein_ngram"]) + 1,
        ).to(device)
    if model_name == "graphdta_gin":
        return GraphDTAGIN(protein_vocab_size=len(PROTEIN_TOKEN) + 1).to(device)
    if model_name == "vidta":
        return VirtualNodeGraphDTA(protein_vocab_size=len(PROTEIN_TOKEN) + 1).to(device)
    if model_name == "cs_dta":
        return CSDTA().to(device)

    from pilot_models import AblationStrucDTA

    variant = "full" if model_name == "strucdta" else model_name
    return AblationStrucDTA(
        variant,
        drug_dim=arrays.drug_embeddings.shape[1],
        target_dim=arrays.protein_embeddings.shape[1],
        geo_dim=arrays.geometric_features.shape[1],
        k=6,
        dropout=0.2,
        num_queries=4,
    ).to(device)


def move_batch(model_name, batch, device):
    if model_name == "embedding_fusion":
        drug, protein, labels, indices = batch
        return (drug.to(device), protein.to(device)), labels.to(device), indices
    if model_name == "deepdta":
        drug, protein, labels, indices = batch
        return (drug.to(device), protein.to(device)), labels.to(device), indices
    if model_name in {"widedta", "hif_dta", "moltrans"}:
        drug_char, drug_word, protein_char, protein_word, labels, indices = batch
        return (
            drug_char.to(device),
            drug_word.to(device),
            protein_char.to(device),
            protein_word.to(device),
        ), labels.to(device), indices
    if model_name == "graphdta_gin":
        graph, protein, labels, indices = batch
        return (graph.to(device), protein.to(device)), labels.to(device), indices
    if model_name == "vidta":
        graph, protein, labels, indices = batch
        return (graph.to(device), protein.to(device)), labels.to(device), indices
    if model_name == "cs_dta":
        drug, drug_mask, protein, protein_mask, labels, indices = batch
        return (
            drug.to(device, dtype=torch.float32),
            drug_mask.to(device),
            protein.to(device, dtype=torch.float32),
            protein_mask.to(device),
        ), labels.to(device), indices
    drug_pc, protein_pc, drug, protein, geo, labels, indices = batch
    return (
        drug_pc.to(device),
        protein_pc.to(device),
        drug.to(device),
        protein.to(device),
        geo.to(device),
    ), labels.to(device), indices


def forward_model(model_name, model, inputs):
    output = model(*inputs)
    if model_name in STRUCDTA_VARIANTS:
        return output
    return output, None


def evaluate(model_name, model, loader, device, preprocessor):
    model.eval()
    predictions, truths, indices = [], [], []
    with torch.no_grad():
        for batch in loader:
            inputs, labels, row_indices = move_batch(model_name, batch, device)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                regression, _ = forward_model(model_name, model, inputs)
            predictions.append(regression.detach().cpu().numpy())
            truths.append(labels.detach().cpu().numpy())
            indices.append(row_indices.numpy())
    pred_scaled = np.concatenate(predictions)
    true_scaled = np.concatenate(truths)
    row_indices = np.concatenate(indices)
    pred = preprocessor.inverse_labels(pred_scaled)
    true = preprocessor.inverse_labels(true_scaled)
    metrics = regression_metrics(true, pred)
    metrics["prediction_min"] = float(np.min(pred))
    metrics["prediction_max"] = float(np.max(pred))
    metrics["truth_min"] = float(np.min(true))
    metrics["truth_max"] = float(np.max(true))
    truth_span = max(metrics["truth_max"] - metrics["truth_min"], 1e-12)
    metrics["prediction_range_flag"] = bool(
        metrics["prediction_min"] < metrics["truth_min"] - 0.5 * truth_span
        or metrics["prediction_max"] > metrics["truth_max"] + 0.5 * truth_span
    )
    return metrics, row_indices, true, pred


def write_predictions(path, indices, true, prediction):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row_index", "y_true", "y_pred"])
        writer.writerows(zip(indices.tolist(), true.tolist(), prediction.tolist()))


class NoSingletonBatchSampler:
    def __init__(self, dataset_size, batch_size):
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)

    def __iter__(self):
        indices = torch.randperm(self.dataset_size).tolist()
        batches = [
            indices[start : start + self.batch_size]
            for start in range(0, self.dataset_size, self.batch_size)
        ]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2].extend(batches.pop())
        yield from batches

    def __len__(self):
        batches = math.ceil(self.dataset_size / self.batch_size)
        if batches > 1 and self.dataset_size % self.batch_size == 1:
            batches -= 1
        return batches


def main():
    args = resolve_defaults(parse_args())
    set_seed(args.seed + args.fold)
    project_root = Path(args.project_root).resolve()
    feature_csv = project_root / "data_preprocessing" / args.dataset / "dta_features.csv"
    point_cloud_dir = project_root / "data_preprocessing" / args.dataset / "point_cloud"
    manifest_root = (
        Path(args.manifest_root)
        if args.manifest_root
        else project_root / "data" / "split_indices"
    )
    manifest_path = manifest_root / f"{args.dataset}_{args.split}_split_indices.json"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.model == "cs_dta":
        metadata_path = (
            Path(args.feature_root) / args.dataset / "cs_dta" / "metadata.json"
        )
        if not metadata_path.exists():
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "prepare_cs_dta_features.py"),
                    "--dataset",
                    args.dataset,
                    "--project-root",
                    str(project_root),
                    "--feature-root",
                    args.feature_root,
                    "--device",
                    args.device,
                ],
                check=True,
            )

    frame = pd.read_csv(feature_csv)
    drug_raw, protein_raw, geo_raw, labels_raw, geo_columns = load_raw_arrays(frame)
    outer_train, outer_test, manifest = load_outer_split(manifest_path, len(frame))
    folds = make_inner_folds(
        outer_train,
        args.split,
        frame["drug_id"].astype(str).to_numpy(),
        frame["protein_id"].astype(str).to_numpy(),
        5,
        args.seed,
    )
    train_idx, validation_idx = folds[args.fold - 1]
    if args.smoke:
        train_idx = train_idx[: args.batch_size]
        validation_idx = validation_idx[: args.batch_size]
        test_idx = outer_test[: args.batch_size]
    else:
        test_idx = outer_test

    preprocessor = FoldPreprocessor()
    arrays = preprocessor.fit_transform(
        drug_raw, protein_raw, geo_raw, labels_raw, train_idx
    )
    wide_vocabs = (
        {
            "drug_ngram": make_ngram_vocabulary(
                frame["smiles"].astype(str).to_numpy()[train_idx], 2
            ),
            "protein_ngram": make_ngram_vocabulary(
                frame["sequence"].astype(str).to_numpy()[train_idx], 3
            ),
        }
        if args.model in {"widedta", "hif_dta", "moltrans"}
        else None
    )
    train_data, train_collate = build_dataset(
        args.model,
        train_idx,
        frame,
        arrays,
        point_cloud_dir,
        args.feature_root,
        wide_vocabs,
        args.dataset,
    )
    validation_data, validation_collate = build_dataset(
        args.model,
        validation_idx,
        frame,
        arrays,
        point_cloud_dir,
        args.feature_root,
        wide_vocabs,
        args.dataset,
    )
    test_data, test_collate = build_dataset(
        args.model,
        test_idx,
        frame,
        arrays,
        point_cloud_dir,
        args.feature_root,
        wide_vocabs,
        args.dataset,
    )
    common_loader = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": args.device.startswith("cuda"),
    }
    if args.model == "colddta":
        train_loader = DataLoader(
            train_data,
            batch_sampler=NoSingletonBatchSampler(len(train_data), args.batch_size),
            collate_fn=train_collate,
            num_workers=args.num_workers,
            pin_memory=args.device.startswith("cuda"),
        )
    else:
        train_loader = DataLoader(
            train_data, shuffle=True, collate_fn=train_collate, **common_loader
        )
    validation_loader = DataLoader(
        validation_data, shuffle=False, collate_fn=validation_collate, **common_loader
    )
    test_loader = DataLoader(
        test_data, shuffle=False, collate_fn=test_collate, **common_loader
    )

    requested_device = torch.device(args.device)
    if requested_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    model = make_model(args.model, arrays, requested_device, wide_vocabs)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if args.model in STRUCDTA_VARIANTS and args.epochs > 1:
        warmup_epochs = min(10, max(1, args.epochs // 5))
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            [
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=1e-6, total_iters=warmup_epochs
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, args.epochs - warmup_epochs)
                ),
            ],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = None
    scaler = torch.amp.GradScaler("cuda", enabled=requested_device.type == "cuda")
    best_ci = -math.inf
    best_epoch = 0
    stale_epochs = 0
    checkpoint_path = output_dir / "best_validation_checkpoint.pt"
    history = []
    start_epoch = 1

    if checkpoint_path.exists() and not (output_dir / "metrics.json").exists():
        checkpoint = torch.load(
            checkpoint_path, map_location=requested_device, weights_only=True
        )
        if (
            checkpoint.get("model") == args.model
            and checkpoint.get("dataset") == args.dataset
            and checkpoint.get("split") == args.split
            and checkpoint.get("fold") == args.fold
        ):
            model.load_state_dict(checkpoint["model_state_dict"])
            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            best_epoch = int(checkpoint.get("epoch", 0))
            best_ci = float(
                checkpoint.get("validation_metrics", {}).get("ci", -math.inf)
            )
            stale_epochs = int(checkpoint.get("stale_epochs", 0))
            history = list(checkpoint.get("history", []))
            start_epoch = best_epoch + 1
            print(
                f"Resuming {args.model} fold {args.fold} from best epoch "
                f"{best_epoch}; start_epoch={start_epoch}",
                flush=True,
            )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            inputs, labels, _ = move_batch(args.model, batch, requested_device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=requested_device.type, enabled=requested_device.type == "cuda"
            ):
                regression, ranking = forward_model(args.model, model, inputs)
                if args.model in {
                    "deepdta",
                    "graphdta_gin",
                    "widedta",
                    "hif_dta",
                    "vidta",
                    "moltrans",
                    "cs_dta",
                }:
                    smooth_loss = F.mse_loss(regression, labels)
                else:
                    smooth_loss = F.smooth_l1_loss(regression, labels, beta=1.0)
                if args.model in STRUCDTA_VARIANTS and args.model != "no_rank_loss":
                    rank_loss = focal_ranknet_loss(ranking, labels)
                    scale = torch.clamp(
                        (rank_loss.detach() + 1e-6) / (smooth_loss.detach() + 1e-6),
                        1.0,
                        100.0,
                    )
                    loss = smooth_loss + scale * rank_loss
                else:
                    loss = smooth_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        if scheduler is not None:
            scheduler.step()

        validation_metrics, _, _, _ = evaluate(
            args.model, model, validation_loader, requested_device, preprocessor
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "validation": validation_metrics,
            }
        )
        if validation_metrics["ci"] > best_ci:
            best_ci = validation_metrics["ci"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "validation_metrics": validation_metrics,
                    "stale_epochs": stale_epochs,
                    "history": history,
                    "model": args.model,
                    "dataset": args.dataset,
                    "split": args.split,
                    "fold": args.fold,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    checkpoint = torch.load(checkpoint_path, map_location=requested_device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics, row_indices, true, prediction = evaluate(
        args.model, model, test_loader, requested_device, preprocessor
    )
    write_predictions(output_dir / "outer_test_predictions.csv", row_indices, true, prediction)
    result = {
        "status": "ok",
        "protocol_version": "matched_nested_v2",
        "dataset": args.dataset,
        "split": args.split,
        "model": args.model,
        "fold": args.fold,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "validation_metrics": checkpoint["validation_metrics"],
        "outer_test_metrics": test_metrics,
        "outer_test_evaluation_count": 1,
        "counts": {
            "inner_train": len(train_idx),
            "inner_validation": len(validation_idx),
            "outer_test": len(test_idx),
        },
        "manifest": {
            "path": str(manifest_path),
            "seed": manifest["seed"],
            "heldout_id_type": manifest["heldout_id_type"],
        },
        "preprocessing": {
            "fit_indices": "inner_train_only",
            "label_min_positive": preprocessor.min_positive,
            "label_lower_bound": preprocessor.label_lower_bound,
            "geometric_columns": geo_columns,
        },
        "implementation": {
            "embedding_fusion": "local pooled ChemBERTa/ESM2 control",
            "deepdta": "official-architecture adapter",
            "graphdta_gin": "official-architecture adapter",
            "widedta": (
                "WideDTA-style matched adapter with parallel character and "
                "n-gram CNN encoders for drug and protein sequences"
            ),
            "hif_dta": (
                "HiF-DTA-style matched adapter with hierarchical character and "
                "n-gram CNN encoders plus gated bilinear fusion"
            ),
            "vidta": (
                "ViDTA-style matched adapter with a virtual-node molecular graph "
                "encoder, protein CNN encoder, and gated attention fusion"
            ),
            "moltrans": (
                "MolTrans-style matched adapter with downsampled drug/protein token "
                "encoders and bidirectional lightweight interaction attention"
            ),
            "cs_dta": (
                "frozen-encoder matched rerun of the released cross-attention architecture "
                "with local "
                "ChemBERTa-77M and ESM2-650M token representations"
            ),
        }[args.model],
        "runtime_seconds": time.time() - started,
        "smoke": args.smoke,
        "history": history,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(jsonable(result), indent=2), encoding="utf-8"
    )
    print(json.dumps(jsonable(result), ensure_ascii=False))


if __name__ == "__main__":
    main()
