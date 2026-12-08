"""Train/evaluate one redesign job on a manifest-defined outer split."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.variable_pointcloud_dataset import VariablePointCloudDataset, variable_pointcloud_collate  # noqa: E402
from models.strucdta_variable import StrucDTAVariable  # noqa: E402


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def rank_loss(pred, truth, max_pairs=1024):
    if pred.numel() < 2:
        return pred.new_zeros(())
    diff = pred[:, None] - pred[None, :]
    labels = (truth[:, None] > truth[None, :]).float()
    mask = truth[:, None] != truth[None, :]
    values = F.binary_cross_entropy_with_logits(diff, labels, reduction="none")[mask]
    if values.numel() > max_pairs:
        values = values.topk(max_pairs).values
    return values.mean() if values.numel() else pred.new_zeros(())


def metrics(pred, truth):
    pred, truth = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    mse = float(np.mean((pred - truth) ** 2)); rmse = math.sqrt(mse)
    mae = float(np.mean(np.abs(pred - truth)))
    pearson = float(pearsonr(pred, truth).statistic) if len(pred) > 1 else float("nan")
    spearman = float(spearmanr(pred, truth).statistic) if len(pred) > 1 else float("nan")
    concordant = 0.0; comparable = 0.0
    for i in range(len(truth)):
        for j in range(i + 1, len(truth)):
            if truth[i] == truth[j]: continue
            comparable += 1
            if (pred[i] - pred[j]) * (truth[i] - truth[j]) > 0: concordant += 1
            elif pred[i] == pred[j]: concordant += 0.5
    ci = float(concordant / comparable) if comparable else float("nan")
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "Pearson": pearson, "Spearman": spearman, "CI": ci}


def evaluate(model, loader, device, label_mean, label_std):
    model.eval(); preds, truths = [], []
    with torch.no_grad():
        for batch in loader:
            tensors = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            pred, _ = model(tensors["drug_pc"], tensors["protein_pc"], tensors["drug_mask"], tensors["protein_mask"],
                            tensors["drug_emb"], tensors["target_emb"], tensors["geo_feat"])
            preds.extend((pred.cpu().numpy() * label_std + label_mean).tolist())
            truths.extend((tensors["affinity"].cpu().numpy() * label_std + label_mean).tolist())
    return metrics(preds, truths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["davis", "kiba"], required=True)
    parser.add_argument("--split", choices=["warm", "drug_cold", "target_cold"], required=True)
    parser.add_argument("--variant", default="full_model")
    parser.add_argument("--outer-split", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--feature-csv", default=None)
    parser.add_argument("--point-cloud-root", required=True)
    parser.add_argument("--manifest-root", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    set_seed(args.seed)
    project, point_root, manifest_root = Path(args.project_root), Path(args.point_cloud_root), Path(args.manifest_root)
    csv_path = Path(args.feature_csv) if args.feature_csv else project / f"data_preprocessing/{args.dataset}/dta_features.csv"
    point_dir = point_root / args.dataset / "point_cloud"
    manifest = json.loads((manifest_root / args.dataset / f"{args.split}.json").read_text(encoding="utf-8"))[args.outer_split - 1]
    train_idx, val_idx, test_idx = manifest["train_indices"], manifest["validation_indices"], manifest["test_indices"]
    raw = pd.read_csv(csv_path)
    label_col = "affinity"
    excluded = {"drug_id", "protein_id", "smiles", "sequence", label_col}
    excluded.update(c for c in raw.columns if c.startswith("emb_drug_") or c.startswith("emb_target_"))
    geo_cols = [c for c in raw.columns if c not in excluded and pd.api.types.is_numeric_dtype(raw[c])]
    train_values = raw.iloc[train_idx]
    stats = {"label_mean": float(train_values[label_col].mean()), "label_std": float(train_values[label_col].std() or 1.0),
             "geo_mean": train_values[geo_cols].mean().to_numpy(dtype=np.float32) if geo_cols else None,
             "geo_std": train_values[geo_cols].std().replace(0, 1).to_numpy(dtype=np.float32) if geo_cols else None}
    common = dict(feature_csv=str(csv_path), point_cloud_dir=str(point_dir), label_column=label_col,
                  drug_max_points=64, protein_max_points=960, sampler="fps", coordinate_variant=args.variant,
                  stats=stats, seed=args.seed)
    train_ds = VariablePointCloudDataset(indices=train_idx, **common)
    val_ds = VariablePointCloudDataset(indices=val_idx, **common)
    test_ds = VariablePointCloudDataset(indices=test_idx, **common)
    loader_args = dict(batch_size=args.batch_size, num_workers=4, pin_memory=True, collate_fn=variable_pointcloud_collate)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)
    sample = train_ds[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = StrucDTAVariable(drug_dim=sample["drug_emb"].numel(), target_dim=sample["target_emb"].numel(),
                             geo_dim=sample["geo_feat"].numel(), atom_feat_dim=sample["drug_pc"].shape[1] - 3,
                             aa_feat_dim=sample["protein_pc"].shape[1] - 3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_ci, best_state, best_epoch, stale_epochs = -float("inf"), None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, 1):
            tensors = {k: v.to(device, non_blocking=True) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                reg, rank = model(tensors["drug_pc"], tensors["protein_pc"], tensors["drug_mask"], tensors["protein_mask"],
                                  tensors["drug_emb"], tensors["target_emb"], tensors["geo_feat"])
                loss = (F.smooth_l1_loss(reg, tensors["affinity"]) + rank_loss(rank, tensors["affinity"])) / args.grad_accum
            scaler.scale(loss).backward()
            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
        val_metrics = evaluate(model, val_loader, device, stats["label_mean"], stats["label_std"])
        print(json.dumps({"epoch": epoch, "val": val_metrics}), flush=True)
        if val_metrics["CI"] > best_ci:
            best_ci, best_epoch = val_metrics["CI"], epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(json.dumps({"early_stop": True, "epoch": epoch, "best_epoch": best_epoch}), flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, stats["label_mean"], stats["label_std"])
    output = Path(args.output_root) / args.dataset / args.split / args.variant / f"outer{args.outer_split}" / f"seed{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "best_epoch": best_epoch}, output / "best_model.pt")
    result = {"args": vars(args), "best_epoch": best_epoch, "validation_ci": best_ci,
              "stopped_epoch": epoch, "test_metrics": test_metrics}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
