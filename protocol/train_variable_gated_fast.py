"""Ultra-fast RAM-cached trainer for StrucDTAGated (static kNN/RBF precomputed per entity)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/root/me/StrucDTA_E0_E3")
from models.strucdta_variable_gated import StrucDTAGated, precompute_entity_geometry


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fast_ci(pred: np.ndarray, truth: np.ndarray) -> float:
    n = len(truth)
    if n < 2:
        return float("nan")
    order = np.argsort(truth, kind="mergesort")
    t_sorted = truth[order]
    p_sorted = pred[order]
    uniq_p, p_ranks = np.unique(p_sorted, return_inverse=True)
    m = len(uniq_p)
    bit = np.zeros(m + 2, dtype=np.int64)
    freq = np.zeros(m + 1, dtype=np.int64)

    def bit_add(idx: int, val: int) -> None:
        idx += 1
        while idx <= m:
            bit[idx] += val
            idx += idx & -idx

    def bit_sum(idx: int) -> int:
        s = 0
        idx += 1
        while idx > 0:
            s += bit[idx]
            idx -= idx & -idx
        return s

    concordant = 0.0
    comparable = 0
    seen = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and t_sorted[j] == t_sorted[i]:
            j += 1
        if seen > 0:
            for k in range(i, j):
                r = int(p_ranks[k])
                less = bit_sum(r - 1) if r > 0 else 0
                eq = int(freq[r])
                concordant += less + 0.5 * eq
                comparable += seen
        for k in range(i, j):
            r = int(p_ranks[k])
            bit_add(r, 1)
            freq[r] += 1
        seen += (j - i)
        i = j
    return float(concordant / comparable) if comparable > 0 else float("nan")


def compute_metrics(preds: np.ndarray, truths: np.ndarray) -> Dict[str, float]:
    mse = float(np.mean((preds - truths) ** 2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(preds - truths)))
    pr = float(pearsonr(truths, preds)[0]) if np.std(preds) > 0 else float("nan")
    sr = float(spearmanr(truths, preds)[0]) if np.std(preds) > 0 else float("nan")
    ci = fast_ci(preds, truths)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "Pearson": pr, "Spearman": sr, "CI": ci}


def _fps_np(coords: np.ndarray, count: int) -> np.ndarray:
    n = coords.shape[0]
    if n <= count:
        return np.arange(n, dtype=np.int64)
    chosen = np.zeros(count, dtype=np.int64)
    dists = np.full(n, np.inf, dtype=np.float32)
    farthest = 0
    for i in range(count):
        chosen[i] = farthest
        diff = coords - coords[farthest]
        d2 = (diff * diff).sum(axis=1)
        dists = np.minimum(dists, d2)
        farthest = int(np.argmax(dists))
    return chosen


def load_entity_point_clouds(df: pd.DataFrame, point_dir: str, drug_max: int = 64, prot_max: int = 512):
    """Load each unique drug and protein point cloud ONCE into RAM (prot_max=512 covers >99% kinase domains)."""
    drug_cache: Dict[str, torch.Tensor] = {}
    prot_cache: Dict[str, torch.Tensor] = {}
    need_drugs = set(df["drug_id"].astype(str).str.strip())
    need_prots = set(df["protein_id"].astype(str).str.strip())

    for d_id, p_id in zip(df["drug_id"].astype(str).str.strip(), df["protein_id"].astype(str).str.strip()):
        want_d = d_id not in drug_cache
        want_p = p_id not in prot_cache
        if not (want_d or want_p):
            if len(drug_cache) == len(need_drugs) and len(prot_cache) == len(need_prots):
                break
            continue
        fp = os.path.join(point_dir, f"{d_id}_{p_id}.npz")
        if not os.path.exists(fp):
            continue
        with np.load(fp) as data:
            if want_d:
                pos = data["drug_pos"].astype(np.float32)
                x = data["drug_x"].astype(np.float32)
                n = min(pos.shape[0], x.shape[0])
                pos, x = pos[:n], x[:n]
                idx = _fps_np(pos, drug_max)
                drug_cache[d_id] = torch.from_numpy(np.concatenate([pos[idx], x[idx]], axis=1))
            if want_p:
                pos = data["protein_pos"].astype(np.float32)
                x = data["protein_x"].astype(np.float32)
                n = min(pos.shape[0], x.shape[0])
                pos, x = pos[:n], x[:n]
                idx = _fps_np(pos, prot_max)
                prot_cache[p_id] = torch.from_numpy(np.concatenate([pos[idx], x[idx]], axis=1))
    return drug_cache, prot_cache


def build_variant_entity_cache(cache: Dict[str, torch.Tensor], variant: str, seed: int,
                               k: int, cutoff: float, shells):
    """Precompute attributes + static E(3)-invariant geometry per unique entity."""
    gen = torch.Generator().manual_seed(seed)
    use_geo = variant in {"random_coordinates", "shuffled_coordinates", "true_coordinates", "full_model"}
    out = {}
    for key in sorted(cache.keys()):
        pts = cache[key].clone()
        coords = pts[:, :3]
        attrs = pts[:, 3:]
        if variant in {"semantic_only", "geometry_descriptors_only"}:
            attrs = torch.zeros_like(attrs)
        elif variant == "random_coordinates":
            scale = coords.std(dim=0).clamp_min(1e-3)
            coords = torch.randn(coords.shape, generator=gen) * scale
        elif variant == "shuffled_coordinates":
            perm = torch.randperm(pts.shape[0], generator=gen)
            coords = coords[perm]
        if use_geo:
            inv5, knn_idx, knn_rad, knn_env, knn_val = precompute_entity_geometry(coords, k=k, cutoff=cutoff, shells=shells)
        else:
            n = pts.shape[0]
            inv5 = torch.zeros(n, 5, dtype=torch.float32)
            knn_idx = torch.zeros(n, k, dtype=torch.long)
            knn_rad = torch.zeros(n, k, 16, dtype=torch.float32)
            knn_env = torch.zeros(n, k, dtype=torch.float32)
            knn_val = torch.zeros(n, k, dtype=torch.bool)
        out[key] = (attrs, inv5, knn_idx, knn_rad, knn_env, knn_val)
    return out


class PrecomputedRAMDataset(Dataset):
    def __init__(self, indices: List[int], drug_ids: List[str], prot_ids: List[str],
                 drug_embs: torch.Tensor, prot_embs: torch.Tensor, geo_feats: torch.Tensor,
                 labels: torch.Tensor, drug_map: dict, prot_map: dict, variant: str):
        self.indices = indices
        self.drug_ids = drug_ids
        self.prot_ids = prot_ids
        self.drug_embs = drug_embs
        self.prot_embs = prot_embs
        self.geo_feats = geo_feats
        self.labels = labels
        self.drug_map = drug_map
        self.prot_map = prot_map
        self.zero_geo = variant in {"semantic_only", "attributes_only", "random_coordinates", "shuffled_coordinates", "true_coordinates"}

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = self.indices[i]
        geo = torch.zeros_like(self.geo_feats[idx]) if self.zero_geo else self.geo_feats[idx]
        return (
            self.drug_map[self.drug_ids[idx]],
            self.prot_map[self.prot_ids[idx]],
            self.drug_embs[idx],
            self.prot_embs[idx],
            geo,
            self.labels[idx],
        )


def _pad_entity_batch(items):
    bsz = len(items)
    max_n = max(x[0].shape[0] for x in items)
    f_dim = items[0][0].shape[1]
    k = items[0][2].shape[1]

    attrs = torch.zeros(bsz, max_n, f_dim, dtype=torch.float32)
    mask = torch.zeros(bsz, max_n, dtype=torch.bool)
    inv5 = torch.zeros(bsz, max_n, 5, dtype=torch.float32)
    idx = torch.zeros(bsz, max_n, k, dtype=torch.long)
    rad = torch.zeros(bsz, max_n, k, 16, dtype=torch.float32)
    env = torch.zeros(bsz, max_n, k, dtype=torch.float32)
    val = torch.zeros(bsz, max_n, k, dtype=torch.bool)
    for i, (a, iv, ix, rd, ev, vl) in enumerate(items):
        n = a.shape[0]
        attrs[i, :n] = a
        mask[i, :n] = True
        inv5[i, :n] = iv
        idx[i, :n] = ix
        rad[i, :n] = rd
        env[i, :n] = ev
        val[i, :n] = vl
    return attrs, mask, inv5, idx, rad, env, val


def fast_collate(batch):
    d_items, p_items, d_embs, p_embs, geos, ys = zip(*batch)
    d_pack = _pad_entity_batch(d_items)
    p_pack = _pad_entity_batch(p_items)
    return d_pack, p_pack, torch.stack(d_embs), torch.stack(p_embs), torch.stack(geos), torch.stack(ys)


def rank_loss_fn(pred: torch.Tensor, truth: torch.Tensor, max_pairs: int = 1024) -> torch.Tensor:
    n = pred.shape[0]
    if n < 2:
        return pred.new_tensor(0.0)
    idx_i, idx_j = torch.triu_indices(n, n, offset=1, device=pred.device)
    if idx_i.numel() > max_pairs:
        perm = torch.randperm(idx_i.numel(), device=pred.device)[:max_pairs]
        idx_i, idx_j = idx_i[perm], idx_j[perm]
    dt = truth[idx_i] - truth[idx_j]
    valid = dt.abs() > 1e-6
    if not valid.any():
        return pred.new_tensor(0.0)
    return F.softplus(-torch.sign(dt[valid]) * (pred[idx_i[valid]] - pred[idx_j[valid]])).mean()


@torch.no_grad()
def evaluate(model, loader, device, label_mean: float, label_std: float, use_geometry: bool, use_pointcloud: bool):
    model.eval()
    preds, truths = [], []
    for d_pack, p_pack, d_emb, t_emb, geo, y in loader:
        d_pack = tuple(t.to(device, non_blocking=True) for t in d_pack)
        p_pack = tuple(t.to(device, non_blocking=True) for t in p_pack)
        d_emb = d_emb.to(device, non_blocking=True)
        t_emb = t_emb.to(device, non_blocking=True)
        geo = geo.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            reg, _ = model(
                d_pack[0], p_pack[0], d_pack[1], p_pack[1],
                d_pack[2], d_pack[3], d_pack[4], d_pack[5], d_pack[6],
                p_pack[2], p_pack[3], p_pack[4], p_pack[5], p_pack[6],
                d_emb, t_emb, geo, use_geometry=use_geometry, use_pointcloud=use_pointcloud,
            )
        preds.append(reg.float().cpu().numpy() * label_std + label_mean)
        truths.append(y.numpy() * label_std + label_mean)
    return compute_metrics(np.concatenate(preds), np.concatenate(truths))


def run_suite(dataset: str, variants: List[str], outer_split: int = 1, seed: int = 42,
              max_epochs: int = 180, patience: int = 20, batch_size: int = 128,
              out_root: str = "/root/autodl-tmp/strucdta_e0_e3/e1_gated_runs"):
    t0 = time.time()
    csv_path = f"/root/autodl-tmp/strucdta_e0_e3/generated_data/{dataset}/variable_features.csv"
    point_dir = f"/root/autodl-tmp/strucdta_e0_e3/generated_data/{dataset}/point_cloud"
    manifest_path = f"/root/me/StrucDTA_E0_E3/results_e0_e3/outer_manifests/{dataset}/target_cold.json"

    print(f"\n[{dataset.upper()}] Loading CSV + caching unique entity point clouds in RAM...", flush=True)
    raw = pd.read_csv(csv_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))[outer_split - 1]
    train_idx, val_idx, test_idx = manifest["train_indices"], manifest["validation_indices"], manifest["test_indices"]

    drug_cols = sorted(c for c in raw.columns if c.startswith("emb_drug_"))
    prot_cols = sorted(c for c in raw.columns if c.startswith("emb_target_"))
    excluded = {"drug_id", "protein_id", "smiles", "sequence", "affinity", *drug_cols, *prot_cols}
    geo_cols = [c for c in raw.columns if c not in excluded and pd.api.types.is_numeric_dtype(raw[c])]

    train_df = raw.iloc[train_idx]
    label_mean = float(train_df["affinity"].mean())
    label_std = float(train_df["affinity"].std() or 1.0)
    geo_mean = train_df[geo_cols].mean().to_numpy(dtype=np.float32)
    geo_std = train_df[geo_cols].std().replace(0, 1).to_numpy(dtype=np.float32)

    drug_embs = torch.from_numpy(raw[drug_cols].to_numpy(dtype=np.float32))
    prot_embs = torch.from_numpy(raw[prot_cols].to_numpy(dtype=np.float32))
    geo_feats = torch.from_numpy(((raw[geo_cols].to_numpy(dtype=np.float32) - geo_mean) / geo_std))
    labels = torch.from_numpy(((raw["affinity"].to_numpy(dtype=np.float32) - label_mean) / label_std))
    drug_ids = raw["drug_id"].astype(str).str.strip().tolist()
    prot_ids = raw["protein_id"].astype(str).str.strip().tolist()

    raw_drug_pc, raw_prot_pc = load_entity_point_clouds(raw, point_dir, drug_max=64, prot_max=512)
    # Filter indices to only pairs present in both caches
    train_idx = [i for i in train_idx if drug_ids[i] in raw_drug_pc and prot_ids[i] in raw_prot_pc]
    val_idx = [i for i in val_idx if drug_ids[i] in raw_drug_pc and prot_ids[i] in raw_prot_pc]
    test_idx = [i for i in test_idx if drug_ids[i] in raw_drug_pc and prot_ids[i] in raw_prot_pc]
    print(f"[{dataset.upper()}] Cached {len(raw_drug_pc)} drugs, {len(raw_prot_pc)} proteins in {time.time()-t0:.1f}s!", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    atom_feat_dim = next(iter(raw_drug_pc.values())).shape[1] - 3
    aa_feat_dim = next(iter(raw_prot_pc.values())).shape[1] - 3

    for variant in variants:
        out_dir = Path(out_root) / dataset / "target_cold" / variant / f"outer{outer_split}" / f"seed{seed}"
        if (out_dir / "metrics.json").exists():
            prev = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            tm = prev["test_metrics"]
            print(f"SKIP {dataset:5s} | {variant:26s} | already done | MSE={tm['MSE']:.4f} | CI={tm['CI']:.4f}", flush=True)
            continue

        vt0 = time.time()
        set_seed(seed)
        use_pc = variant not in {"semantic_only", "geometry_descriptors_only"}
        use_geo = variant in {"random_coordinates", "shuffled_coordinates", "true_coordinates", "full_model"}

        d_map = build_variant_entity_cache(raw_drug_pc, variant, seed=seed, k=8, cutoff=8.0, shells=(2.0, 4.5, 8.0))
        p_map = build_variant_entity_cache(raw_prot_pc, variant, seed=seed + 1000, k=12, cutoff=15.0, shells=(6.0, 10.0, 15.0))

        train_ds = PrecomputedRAMDataset(train_idx, drug_ids, prot_ids, drug_embs, prot_embs, geo_feats, labels, d_map, p_map, variant)
        val_ds = PrecomputedRAMDataset(val_idx, drug_ids, prot_ids, drug_embs, prot_embs, geo_feats, labels, d_map, p_map, variant)
        test_ds = PrecomputedRAMDataset(test_idx, drug_ids, prot_ids, drug_embs, prot_embs, geo_feats, labels, d_map, p_map, variant)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=fast_collate)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=fast_collate)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, collate_fn=fast_collate)

        model = StrucDTAGated(
            drug_dim=drug_embs.shape[1], target_dim=prot_embs.shape[1], geo_dim=geo_feats.shape[1],
            atom_feat_dim=atom_feat_dim, aa_feat_dim=aa_feat_dim, pc_embed_dim=192, dropout=0.25
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

        best_ci, best_epoch, stale = -float("inf"), 0, 0
        best_state = None
        for epoch in range(1, max_epochs + 1):
            model.train()
            for d_pack, p_pack, d_emb, t_emb, geo, y in train_loader:
                d_pack = tuple(t.to(device, non_blocking=True) for t in d_pack)
                p_pack = tuple(t.to(device, non_blocking=True) for t in p_pack)
                d_emb = d_emb.to(device, non_blocking=True)
                t_emb = t_emb.to(device, non_blocking=True)
                geo = geo.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    reg, rank = model(
                        d_pack[0], p_pack[0], d_pack[1], p_pack[1],
                        d_pack[2], d_pack[3], d_pack[4], d_pack[5], d_pack[6],
                        p_pack[2], p_pack[3], p_pack[4], p_pack[5], p_pack[6],
                        d_emb, t_emb, geo, use_geometry=use_geo, use_pointcloud=use_pc,
                    )
                    loss = F.smooth_l1_loss(reg, y) + 0.5 * rank_loss_fn(rank, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            val_m = evaluate(model, val_loader, device, label_mean, label_std, use_geo, use_pc)
            if val_m["CI"] > best_ci:
                best_ci, best_epoch, stale = val_m["CI"], epoch, 0
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        test_m = evaluate(model, test_loader, device, label_mean, label_std, use_geo, use_pc)
        elapsed = time.time() - vt0

        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "best_epoch": best_epoch}, out_dir / "best_model.pt")
        res = {
            "dataset": dataset, "split": "target_cold", "variant": variant,
            "outer_split": outer_split, "seed": seed, "best_epoch": best_epoch,
            "stopped_epoch": epoch, "elapsed_sec": round(elapsed, 1),
            "validation_ci": best_ci, "test_metrics": test_m,
        }
        (out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"DONE {dataset:5s} | {variant:26s} | ep={best_epoch:3d}/{epoch:3d} ({elapsed:5.1f}s) | "
            f"MSE={test_m['MSE']:.4f} | CI={test_m['CI']:.4f} | r={test_m['Pearson']:.4f} | rho={test_m['Spearman']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["davis", "kiba"], required=True)
    ap.add_argument("--variants", nargs="+", default=[
        "true_coordinates", "full_model", "attributes_only",
        "random_coordinates", "shuffled_coordinates", "semantic_only", "geometry_descriptors_only"
    ])
    ap.add_argument("--outer-split", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-epochs", type=int, default=180)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()
    run_suite(args.dataset, args.variants, args.outer_split, args.seed, args.max_epochs, args.patience, args.batch_size)
