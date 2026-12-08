"""All-in-one server audit for:
- Complete Davis 7/7 E1 Gated summary
- E6: 3D rotation/translation invariance, Gaussian noise perturbation, pLDDT quality stratification
- E7: BindingDB External ErbB Precision@K, Enrichment Factor (EF@1%/5%/10%), per-target ranking
- E8: E2 95% CIs + 1,000-iter entity-level cluster bootstrap + Holm-Bonferroni & BH-FDR corrections
- E3: Train-test max ECFP4 similarity distributions for Davis & KIBA drug-cold splits
"""

import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader

sys.path.insert(0, "/root/me/StrucDTA_E0_E3")
sys.path.insert(0, "/root/me/StrucDTA_E0_E3/protocol")

from models.strucdta_variable_gated import StrucDTAGated
from train_variable_gated_fast import (
    PrecomputedRAMDataset,
    build_variant_entity_cache,
    compute_metrics,
    fast_ci,
    fast_collate,
    load_entity_point_clouds,
)

OUT_DIR = "/root/me/StrucDTA_E0_E3/results_e0_e3/e0_audit/full_supplement_audits"
os.makedirs(OUT_DIR, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

report = {}

# =========================================================================
# 1. Davis 7/7 E1 Gated Summary
# =========================================================================
print("=== [1/5] Summarizing Davis 7/7 E1 Gated Runs ===", flush=True)
gated_rows = []
for p in sorted(glob.glob("/root/autodl-tmp/strucdta_e0_e3/e1_gated_runs/davis/target_cold/*/outer1/seed42/metrics.json")):
    d = json.load(open(p, encoding="utf-8"))
    tm = d["test_metrics"]
    gated_rows.append({
        "dataset": d["dataset"], "variant": d["variant"],
        "best_epoch": d["best_epoch"], "stopped_epoch": d["stopped_epoch"],
        "elapsed_sec": d["elapsed_sec"], "val_ci": d["validation_ci"],
        **tm,
    })
df_gated = pd.DataFrame(gated_rows).sort_values("CI", ascending=False)
df_gated.to_csv(os.path.join(OUT_DIR, "davis_e1_gated_7variants.csv"), index=False)
report["davis_e1_gated_7variants"] = df_gated.to_dict(orient="records")
print(df_gated[["variant", "MSE", "Pearson", "Spearman", "CI"]].to_string(index=False), flush=True)

# =========================================================================
# 2. E6: 3D Rotation/Translation Invariance, Coordinate Noise, pLDDT Tiers
# =========================================================================
print("\n=== [2/5] Running E6 3D Robustness & pLDDT Stratification ===", flush=True)
raw_davis = pd.read_csv("/root/autodl-tmp/strucdta_e0_e3/generated_data/davis/variable_features.csv")
manifest_davis = json.loads(Path("/root/me/StrucDTA_E0_E3/results_e0_e3/outer_manifests/davis/target_cold.json").read_text())[0]
train_idx = manifest_davis["train_indices"]
test_idx = manifest_davis["test_indices"]

drug_cols = sorted(c for c in raw_davis.columns if c.startswith("emb_drug_"))
prot_cols = sorted(c for c in raw_davis.columns if c.startswith("emb_target_"))
excluded = {"drug_id", "protein_id", "smiles", "sequence", "affinity", *drug_cols, *prot_cols}
geo_cols = [c for c in raw_davis.columns if c not in excluded and pd.api.types.is_numeric_dtype(raw_davis[c])]

tr_df = raw_davis.iloc[train_idx]
label_mean = float(tr_df["affinity"].mean())
label_std = float(tr_df["affinity"].std() or 1.0)
geo_mean = tr_df[geo_cols].mean().to_numpy(dtype=np.float32)
geo_std = tr_df[geo_cols].std().replace(0, 1).to_numpy(dtype=np.float32)

drug_embs = torch.from_numpy(raw_davis[drug_cols].to_numpy(dtype=np.float32))
prot_embs = torch.from_numpy(raw_davis[prot_cols].to_numpy(dtype=np.float32))
geo_feats = torch.from_numpy(((raw_davis[geo_cols].to_numpy(dtype=np.float32) - geo_mean) / geo_std))
labels = torch.from_numpy(((raw_davis["affinity"].to_numpy(dtype=np.float32) - label_mean) / label_std))
drug_ids = raw_davis["drug_id"].astype(str).str.strip().tolist()
prot_ids = raw_davis["protein_id"].astype(str).str.strip().tolist()

raw_drug_pc, raw_prot_pc = load_entity_point_clouds(
    raw_davis, "/root/autodl-tmp/strucdta_e0_e3/generated_data/davis/point_cloud", drug_max=64, prot_max=512
)
atom_dim = next(iter(raw_drug_pc.values())).shape[1] - 3
aa_dim = next(iter(raw_prot_pc.values())).shape[1] - 3

@torch.no_grad()
def predict_with_cache(model, variant, d_raw, p_raw, use_geo, use_pc):
    d_map = build_variant_entity_cache(d_raw, variant, seed=42, k=8, cutoff=8.0, shells=(2.0, 4.5, 8.0))
    p_map = build_variant_entity_cache(p_raw, variant, seed=1042, k=12, cutoff=15.0, shells=(6.0, 10.0, 15.0))
    ds = PrecomputedRAMDataset(test_idx, drug_ids, prot_ids, drug_embs, prot_embs, geo_feats, labels, d_map, p_map, variant)
    loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=2, collate_fn=fast_collate)
    model.eval()
    preds, truths = [], []
    for d_pack, p_pack, d_emb, t_emb, geo, y in loader:
        d_pack = tuple(t.to(device) for t in d_pack)
        p_pack = tuple(t.to(device) for t in p_pack)
        d_emb, t_emb, geo = d_emb.to(device), t_emb.to(device), geo.to(device)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            reg, _ = model(
                d_pack[0], p_pack[0], d_pack[1], p_pack[1],
                d_pack[2], d_pack[3], d_pack[4], d_pack[5], d_pack[6],
                p_pack[2], p_pack[3], p_pack[4], p_pack[5], p_pack[6],
                d_emb, t_emb, geo, use_geometry=use_geo, use_pointcloud=use_pc,
            )
        preds.append(reg.float().cpu().numpy() * label_std + label_mean)
        truths.append(y.numpy() * label_std + label_mean)
    return np.concatenate(preds), np.concatenate(truths)

def load_gated_ckpt(variant):
    ck_path = f"/root/autodl-tmp/strucdta_e0_e3/e1_gated_runs/davis/target_cold/{variant}/outer1/seed42/best_model.pt"
    m = StrucDTAGated(
        drug_dim=drug_embs.shape[1], target_dim=prot_embs.shape[1], geo_dim=geo_feats.shape[1],
        atom_feat_dim=atom_dim, aa_feat_dim=aa_dim, pc_embed_dim=192, dropout=0.25
    ).to(device)
    sd = torch.load(ck_path, map_location=device)["model_state_dict"]
    sd = {k.replace(".edge_gate.0.", ".edge_gate."): v for k, v in sd.items()}
    m.load_state_dict(sd)
    m.eval()
    return m

# Collect test predictions for ALL 7 Davis gated variants (needed for E8 cluster bootstrap + E6)
davis_test_preds = {}
davis_truth = None
for v in ["true_coordinates", "full_model", "attributes_only", "random_coordinates", "shuffled_coordinates", "semantic_only", "geometry_descriptors_only"]:
    use_pc = v not in {"semantic_only", "geometry_descriptors_only"}
    use_geo = v in {"random_coordinates", "shuffled_coordinates", "true_coordinates", "full_model"}
    m = load_gated_ckpt(v)
    pr, tr = predict_with_cache(m, v, raw_drug_pc, raw_prot_pc, use_geo, use_pc)
    davis_test_preds[v] = pr
    davis_truth = tr

# E6a: Rotation & Translation invariance on true_coordinates (5 random SO(3) rotations + 5 random translations)
m_true = load_gated_ckpt("true_coordinates")
base_pred = davis_test_preds["true_coordinates"]
rng = np.random.default_rng(2026)

rot_max_diffs, rot_mean_diffs = [], []
for _ in range(5):
    A = rng.normal(size=(3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    R = torch.from_numpy(Q.astype(np.float32))
    d_rot = {k: torch.cat([v[:, :3] @ R.T, v[:, 3:]], dim=1) for k, v in raw_drug_pc.items()}
    p_rot = {k: torch.cat([v[:, :3] @ R.T, v[:, 3:]], dim=1) for k, v in raw_prot_pc.items()}
    pr_rot, _ = predict_with_cache(m_true, "true_coordinates", d_rot, p_rot, True, True)
    diff = np.abs(pr_rot - base_pred)
    rot_max_diffs.append(float(diff.max()))
    rot_mean_diffs.append(float(diff.mean()))

trans_max_diffs, trans_mean_diffs = [], []
for _ in range(5):
    t_d = torch.from_numpy(rng.uniform(-100, 100, size=(1, 3)).astype(np.float32))
    t_p = torch.from_numpy(rng.uniform(-100, 100, size=(1, 3)).astype(np.float32))
    d_tr = {k: torch.cat([v[:, :3] + t_d, v[:, 3:]], dim=1) for k, v in raw_drug_pc.items()}
    p_tr = {k: torch.cat([v[:, :3] + t_p, v[:, 3:]], dim=1) for k, v in raw_prot_pc.items()}
    pr_tr, _ = predict_with_cache(m_true, "true_coordinates", d_tr, p_tr, True, True)
    diff = np.abs(pr_tr - base_pred)
    trans_max_diffs.append(float(diff.max()))
    trans_mean_diffs.append(float(diff.mean()))

# E6b: Coordinate Gaussian noise sensitivity
noise_rows = []
for sigma in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]:
    if sigma == 0.0:
        pr_n = base_pred
    else:
        g = torch.Generator().manual_seed(int(sigma * 1000) + 7)
        d_n = {k: torch.cat([v[:, :3] + torch.randn(v[:, :3].shape, generator=g) * sigma, v[:, 3:]], dim=1) for k, v in raw_drug_pc.items()}
        p_n = {k: torch.cat([v[:, :3] + torch.randn(v[:, :3].shape, generator=g) * sigma, v[:, 3:]], dim=1) for k, v in raw_prot_pc.items()}
        pr_n, _ = predict_with_cache(m_true, "true_coordinates", d_n, p_n, True, True)
    met = compute_metrics(pr_n, davis_truth)
    noise_rows.append({"sigma_A": sigma, **met})
pd.DataFrame(noise_rows).to_csv(os.path.join(OUT_DIR, "e6_coordinate_noise_robustness.csv"), index=False)

# E6c: Protein pLDDT quality stratification
df_plddt = pd.read_csv("/root/me/StrucDTA_E0_E3/results_e0_e3/e0_audit/detailed_audit/davis_protein_structure_quality.csv")
plddt_map = dict(zip(df_plddt["protein_id"].astype(str), df_plddt["bfactor_or_plddt_mean"]))
test_prots = [prot_ids[i] for i in test_idx]
test_plddt = np.array([plddt_map.get(p, np.nan) for p in test_prots])

strat_rows = []
tiers = [("Very High (pLDDT >= 90)", test_plddt >= 90.0),
         ("High (80 <= pLDDT < 90)", (test_plddt >= 80.0) & (test_plddt < 90.0)),
         ("Moderate/Low (pLDDT < 80)", test_plddt < 80.0)]
for tname, mask in tiers:
    n_pairs = int(mask.sum())
    n_prots = len(set(p for p, ok in zip(test_prots, mask) if ok))
    if n_pairs < 10:
        continue
    for v in ["true_coordinates", "attributes_only", "random_coordinates"]:
        met = compute_metrics(davis_test_preds[v][mask], davis_truth[mask])
        strat_rows.append({"pLDDT_tier": tname, "n_proteins": n_prots, "n_pairs": n_pairs, "variant": v, **met})
pd.DataFrame(strat_rows).to_csv(os.path.join(OUT_DIR, "e6_plddt_quality_stratification.csv"), index=False)

report["e6_robustness"] = {
    "rotation_invariance_5_SO3": {"max_abs_diff": max(rot_max_diffs), "mean_abs_diff": float(np.mean(rot_mean_diffs))},
    "translation_invariance_5_shifts": {"max_abs_diff": max(trans_max_diffs), "mean_abs_diff": float(np.mean(trans_mean_diffs))},
    "coordinate_noise": noise_rows,
    "plddt_stratification": strat_rows,
}
print(f"E6 Rotation max|diff|={max(rot_max_diffs):.2e} | Translation max|diff|={max(trans_max_diffs):.2e}", flush=True)

# =========================================================================
# 3. E7: External BindingDB Enrichment (Precision@K, EF@1%/5%/10%, Per-Target)
# =========================================================================
print("\n=== [3/5] Computing E7 External BindingDB Enrichment & Per-Target Metrics ===", flush=True)
erbb_base = "/root/me/point_cloud_model/experiments/bindingdb_external_validation/erbb_family_external"
sdta_path = f"{erbb_base}/eval_drug_novel_kdki/bindingdb_external_predictions_davis_drug_cold.csv"

# Inspect last columns of sdta_path cleanly
sdta_cols = list(pd.read_csv(sdta_path, nrows=1).columns)
pred_col_sdta = [c for c in sdta_cols if "pred" in c.lower() or "ensemble" in c.lower() or "mean" in c.lower()]
# Keep drug_id, protein_id, affinity + last 8 cols
keep_cols = ["drug_id", "protein_id", "affinity"] + [c for c in sdta_cols[-8:] if c not in ("drug_id", "protein_id", "affinity")]
df_sdta = pd.read_csv(sdta_path, usecols=keep_cols)
print("StrucDTA tail cols:", keep_cols, flush=True)

# Find exact ensemble pred column (compare Spearman to known 0.328566)
best_col = None
for c in keep_cols[3:]:
    if pd.api.types.is_numeric_dtype(df_sdta[c]):
        sr = spearmanr(df_sdta["affinity"], df_sdta[c])[0]
        if abs(sr - 0.328566) < 0.01:
            best_col = c
            break
if best_col is None:
    best_col = keep_cols[-1]
print(f"Selected StrucDTA ensemble column: {best_col}", flush=True)

erbb_models = {"StrucDTA": df_sdta[best_col].to_numpy(dtype=float)}
erbb_truth = df_sdta["affinity"].to_numpy(dtype=float)
erbb_drugs = df_sdta["drug_id"].astype(str).to_numpy()
erbb_prots = df_sdta["protein_id"].astype(str).to_numpy()

# Load 5-fold ensemble predictions for each baseline
for bname in ["embedding_fusion", "graphdta_gin", "deepdta", "widedta"]:
    fold_dfs = []
    for fold in range(1, 6):
        fp = f"{erbb_base}/baselines_davis_drug_cold/trained/{bname}/fold{fold}/outer_test_predictions.csv"
        if os.path.exists(fp):
            fdf = pd.read_csv(fp)
            pcol = [c for c in fdf.columns if "pred" in c.lower()][-1]
            fold_dfs.append(fdf[["drug_id", "protein_id", pcol]].rename(columns={pcol: f"f{fold}"}))
    if fold_dfs:
        merged = fold_dfs[0]
        for fd in fold_dfs[1:]:
            merged = merged.merge(fd, on=["drug_id", "protein_id"], how="inner")
        merged["ens"] = merged[[f"f{i}" for i in range(1, len(fold_dfs)+1)]].mean(axis=1)
        # Align to df_sdta order
        aligned = df_sdta[["drug_id", "protein_id"]].merge(merged[["drug_id", "protein_id", "ens"]], on=["drug_id", "protein_id"], how="left")
        erbb_models[bname] = aligned["ens"].to_numpy(dtype=float)

def enrichment_metrics(preds, truths, prots, active_thresh=7.0):
    valid = np.isfinite(preds) & np.isfinite(truths)
    p, y, prt = preds[valid], truths[valid], prots[valid]
    n = len(y)
    actives = (y >= active_thresh).astype(int)
    base_rate = actives.mean()
    order = np.argsort(-p)
    act_sorted = actives[order]

    out = compute_metrics(p, y)
    out["n_pairs"] = int(n)
    out["active_base_rate_pAff_ge7"] = round(float(base_rate), 4)
    for k in [10, 20, 50, 100]:
        if n >= k:
            out[f"Precision@{k}"] = round(float(act_sorted[:k].mean()), 4)
    for pct in [1, 5, 10]:
        k = max(1, int(round(n * pct / 100.0)))
        out[f"EF@{pct}%"] = round(float(act_sorted[:k].mean() / base_rate), 3) if base_rate > 0 else float("nan")
    # Per-target mean Spearman & CI
    pt_s, pt_c = [], []
    for u in np.unique(prt):
        m = (prt == u)
        if m.sum() >= 10 and np.std(p[m]) > 0 and np.std(y[m]) > 0:
            pt_s.append(float(spearmanr(y[m], p[m])[0]))
            pt_c.append(fast_ci(p[m], y[m]))
    out["n_targets_eval"] = len(pt_s)
    out["per_target_spearman_mean"] = round(float(np.mean(pt_s)), 4) if pt_s else float("nan")
    out["per_target_ci_mean"] = round(float(np.mean(pt_c)), 4) if pt_c else float("nan")
    return out

e7_rows = []
for mname, mpred in erbb_models.items():
    row = {"model": mname}
    row.update(enrichment_metrics(mpred, erbb_truth, erbb_prots, active_thresh=7.0))
    e7_rows.append(row)
df_e7 = pd.DataFrame(e7_rows)
df_e7.to_csv(os.path.join(OUT_DIR, "e7_bindingdb_erbb_enrichment.csv"), index=False)
report["e7_bindingdb_erbb_enrichment"] = e7_rows
print(df_e7[["model", "Spearman", "CI", "Precision@50", "EF@1%", "EF@5%", "per_target_spearman_mean"]].to_string(index=False), flush=True)

# =========================================================================
# 4. E8: Statistical Analysis (E2 95% CIs + 1,000-iter Cluster Bootstrap + Holm/FDR)
# =========================================================================
print("\n=== [4/5] Running E8 Statistical Tests & Entity Cluster Bootstrap ===", flush=True)
def holm_and_fdr(pvals):
    m = len(pvals)
    idx = np.argsort(pvals)
    holm = np.zeros(m)
    prev = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (m - rank))
        prev = max(prev, val)
        holm[i] = prev
    fdr = np.zeros(m)
    prev_f = 1.0
    for rank in range(m - 1, -1, -1):
        i = idx[rank]
        val = min(1.0, pvals[i] * m / (rank + 1))
        prev_f = min(prev_f, val)
        fdr[i] = prev_f
    return holm.tolist(), fdr.tolist()

def cluster_bootstrap_diff(pred_a, pred_b, truth, clusters, n_boot=1000, seed=42):
    """Cluster bootstrap resampling by unique entity (protein or drug)."""
    valid = np.isfinite(pred_a) & np.isfinite(pred_b) & np.isfinite(truth)
    pa, pb, y, cl = pred_a[valid], pred_b[valid], truth[valid], clusters[valid]
    uniq_cl = np.unique(cl)
    cl_to_idx = [np.where(cl == u)[0] for u in uniq_cl]
    n_cl = len(uniq_cl)

    obs_dci = fast_ci(pa, y) - fast_ci(pb, y)
    obs_drho = float(spearmanr(y, pa)[0] - spearmanr(y, pb)[0])
    obs_dmse = float(np.mean((pa - y) ** 2) - np.mean((pb - y) ** 2))

    rng_b = np.random.default_rng(seed)
    boot_dci, boot_drho, boot_dmse = [], [], []
    for _ in range(n_boot):
        draw = rng_b.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_to_idx[d] for d in draw])
        ya = y[idx]
        if np.std(ya) == 0:
            continue
        boot_dci.append(fast_ci(pa[idx], ya) - fast_ci(pb[idx], ya))
        boot_drho.append(float(spearmanr(ya, pa[idx])[0] - spearmanr(ya, pb[idx])[0]))
        boot_dmse.append(float(np.mean((pa[idx] - ya) ** 2) - np.mean((pb[idx] - ya) ** 2)))

    def summarize(obs, arr):
        a = np.array(arr)
        lo, hi = float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))
        # Two-sided percentile bootstrap p-value against H0: diff = 0
        p_pos = float((a >= 0).mean())
        p_neg = float((a <= 0).mean())
        pval = max(1.0 / (len(a) + 1), 2.0 * min(p_pos, p_neg))
        return {"diff": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_raw": round(min(1.0, pval), 5)}

    return {
        "n_clusters": int(n_cl),
        "n_boot": len(boot_dci),
        "delta_CI": summarize(obs_dci, boot_dci),
        "delta_Spearman": summarize(obs_drho, boot_drho),
        "delta_MSE": summarize(obs_dmse, boot_dmse),
    }

# E8a: Cluster bootstrap on BindingDB ErbB (clustered by unique external drug_id)
erbb_boot = []
for bname in ["embedding_fusion", "graphdta_gin", "deepdta", "widedta"]:
    if bname in erbb_models:
        res = cluster_bootstrap_diff(erbb_models["StrucDTA"], erbb_models[bname], erbb_truth, erbb_drugs, n_boot=1000, seed=42)
        erbb_boot.append({"comparison": f"StrucDTA vs {bname}", **res})
p_ci_erbb = [r["delta_CI"]["p_raw"] for r in erbb_boot]
h_ci, f_ci = holm_and_fdr(p_ci_erbb)
p_rh_erbb = [r["delta_Spearman"]["p_raw"] for r in erbb_boot]
h_rh, f_rh = holm_and_fdr(p_rh_erbb)
for i, r in enumerate(erbb_boot):
    r["delta_CI"]["p_holm"] = round(h_ci[i], 5)
    r["delta_CI"]["p_fdr"] = round(f_ci[i], 5)
    r["delta_Spearman"]["p_holm"] = round(h_rh[i], 5)
    r["delta_Spearman"]["p_fdr"] = round(f_rh[i], 5)

# E8b: Cluster bootstrap on Davis E1 Gated (clustered by unique unseen test protein_id!)
davis_boot = []
test_prot_arr = np.array(test_prots)
for comp in ["attributes_only", "random_coordinates", "shuffled_coordinates", "semantic_only", "geometry_descriptors_only"]:
    res = cluster_bootstrap_diff(davis_test_preds["true_coordinates"], davis_test_preds[comp], davis_truth, test_prot_arr, n_boot=1000, seed=42)
    davis_boot.append({"comparison": f"true_coordinates vs {comp}", **res})
p_ci_d = [r["delta_CI"]["p_raw"] for r in davis_boot]
h_d, f_d = holm_and_fdr(p_ci_d)
p_rh_d = [r["delta_Spearman"]["p_raw"] for r in davis_boot]
hr_d, fr_d = holm_and_fdr(p_rh_d)
for i, r in enumerate(davis_boot):
    r["delta_CI"]["p_holm"] = round(h_d[i], 5)
    r["delta_CI"]["p_fdr"] = round(f_d[i], 5)
    r["delta_Spearman"]["p_holm"] = round(hr_d[i], 5)
    r["delta_Spearman"]["p_fdr"] = round(fr_d[i], 5)

# E8c: E2 multi-outer 95% t-CIs
e2_rows = []
for p in sorted(glob.glob("/root/autodl-tmp/strucdta_e0_e3/e2_full_runs/**/metrics.json", recursive=True)):
    d = json.load(open(p))
    a = d["args"]
    tm = d["test_metrics"]
    e2_rows.append({"dataset": a["dataset"], "variant": a["variant"], "outer": a["outer_split"], **tm})
df_e2 = pd.DataFrame(e2_rows)
e2_ci_rows = []
for (ds, var), grp in df_e2.groupby(["dataset", "variant"]):
    # For KIBA, keep common outer 1..3 for fair comparison across all 4 variants
    if ds == "kiba":
        grp = grp[grp["outer"].isin([1, 2, 3])]
    n = len(grp)
    row = {"dataset": ds, "variant": var, "n_outer": n}
    for col in ["MSE", "CI", "Pearson", "Spearman"]:
        vals = grp[col].to_numpy(dtype=float)
        mean = float(vals.mean())
        sd = float(vals.std(ddof=1)) if n > 1 else 0.0
        half = float(stats.t.ppf(0.975, df=n - 1) * sd / math.sqrt(n)) if n > 1 else 0.0
        row[f"{col}_mean"] = round(mean, 4)
        row[f"{col}_sd"] = round(sd, 4)
        row[f"{col}_ci95"] = f"[{mean - half:.4f}, {mean + half:.4f}]"
    e2_ci_rows.append(row)
pd.DataFrame(e2_ci_rows).to_csv(os.path.join(OUT_DIR, "e8_e2_outer_ci95.csv"), index=False)

report["e8_statistics"] = {
    "bindingdb_erbb_drug_cluster_bootstrap": erbb_boot,
    "davis_e1_gated_protein_cluster_bootstrap": davis_boot,
    "e2_outer_split_95ci": e2_ci_rows,
}

# =========================================================================
# 5. E3: Existing Drug-Cold Train-Test Max ECFP4 Similarity Audit
# =========================================================================
print("\n=== [5/5] Running E3 Drug-Cold Train-Test Similarity Audit ===", flush=True)
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
e3_sim = {}
for ds, csv_p, sp_p in [
    ("Davis", "/root/me/point_cloud_model/data_preprocessing/davis/dta_features.csv",
     "/root/me/point_cloud_model/submission/release_staging/data/split_indices/davis_drug_cold_split_indices.json"),
    ("KIBA", "/root/me/point_cloud_model/data_preprocessing/kiba/dta_features.csv",
     "/root/me/point_cloud_model/submission/release_staging/data/split_indices/kiba_drug_cold_split_indices.json"),
]:
    df_s = pd.read_csv(csv_p, usecols=["drug_id", "smiles"])
    sp = json.load(open(sp_p))
    tr_u = df_s.iloc[sp["train_indices"]].drop_duplicates(subset=["drug_id"])
    te_u = df_s.iloc[sp["test_indices"]].drop_duplicates(subset=["drug_id"])
    tr_fps = [mgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in tr_u["smiles"] if Chem.MolFromSmiles(s) is not None]
    te_fps = [mgen.GetFingerprint(Chem.MolFromSmiles(s)) for s in te_u["smiles"] if Chem.MolFromSmiles(s) is not None]
    max_sims = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, tr_fps)) for fp in te_fps])
    e3_sim[f"{ds}_drug_cold"] = {
        "n_train_drugs": len(tr_fps),
        "n_test_drugs": len(te_fps),
        "max_ecfp4_mean_sd": f"{max_sims.mean():.4f} ± {max_sims.std():.4f}",
        "max_ecfp4_median_iqr": f"{np.median(max_sims):.4f} [{np.quantile(max_sims,0.25):.4f}, {np.quantile(max_sims,0.75):.4f}]",
        "pct_ge_0.8": round(float((max_sims >= 0.8).mean() * 100), 2),
        "pct_ge_0.6": round(float((max_sims >= 0.6).mean() * 100), 2),
        "pct_ge_0.4": round(float((max_sims >= 0.4).mean() * 100), 2),
        "pct_lt_0.4": round(float((max_sims < 0.4).mean() * 100), 2),
    }
report["e3_drug_cold_similarity_audit"] = e3_sim

out_json = os.path.join(OUT_DIR, "full_e6_e7_e8_e3_report.json")
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print("\n=== ALL E6/E7/E8/E3 AUDITS COMPLETE! Saved to:", out_json, "===", flush=True)
