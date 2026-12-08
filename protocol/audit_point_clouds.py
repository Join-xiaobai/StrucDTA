"""Audit point-cloud sizes, dimensions, and duplicate rows in stored NPZ files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize_dataset(name, csv_path, point_dir, output_dir):
    df = pd.read_csv(csv_path, usecols=["drug_id", "protein_id"])
    pairs = df.astype(str).drop_duplicates()
    drug_counts, protein_counts, rows = [], [], []
    for drug_id, protein_id in pairs.itertuples(index=False, name=None):
        path = point_dir / f"{drug_id}_{protein_id}.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            drug_pos, drug_feat = np.asarray(data["drug_pos"]), np.asarray(data["drug_x"])
            protein_pos, protein_feat = np.asarray(data["protein_pos"]), np.asarray(data["protein_x"])
        drug_n = min(len(drug_pos), len(drug_feat))
        protein_n = min(len(protein_pos), len(protein_feat))
        drug_counts.append(drug_n)
        protein_counts.append(protein_n)
        drug_dup = int(drug_n - np.unique(np.round(np.concatenate([drug_pos[:drug_n], drug_feat[:drug_n]], axis=1), 6), axis=0).shape[0])
        protein_dup = int(protein_n - np.unique(np.round(np.concatenate([protein_pos[:protein_n], protein_feat[:protein_n]], axis=1), 6), axis=0).shape[0])
        rows.append({"drug_id": drug_id, "protein_id": protein_id, "drug_points": drug_n,
                     "protein_points": protein_n, "drug_duplicate_rows": drug_dup,
                     "protein_duplicate_rows": protein_dup, "drug_feature_dim": int(drug_feat.shape[1]),
                     "protein_feature_dim": int(protein_feat.shape[1])})
    summary = {
        "dataset": name, "unique_pairs": int(len(pairs)), "files_found": int(len(rows)),
        "drug_points": {"min": int(min(drug_counts)), "median": float(np.median(drug_counts)), "max": int(max(drug_counts))} if drug_counts else {},
        "protein_points": {"min": int(min(protein_counts)), "median": float(np.median(protein_counts)), "max": int(max(protein_counts))} if protein_counts else {},
        "drug_duplicate_rows_total": int(sum(r["drug_duplicate_rows"] for r in rows)),
        "protein_duplicate_rows_total": int(sum(r["protein_duplicate_rows"] for r in rows)),
        "drug_feature_dims": sorted({r["drug_feature_dim"] for r in rows}),
        "protein_feature_dims": sorted({r["protein_feature_dim"] for r in rows}),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{name}_point_cloud_rows.json").write_text(json.dumps(rows), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    summaries = [
        summarize_dataset("davis", root / "data_preprocessing/davis/dta_features.csv", root / "data_preprocessing/davis/point_cloud", output),
        summarize_dataset("kiba", root / "data_preprocessing/kiba/dta_features.csv", root / "data_preprocessing/kiba/point_cloud", output),
    ]
    (output / "point_cloud_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    for summary in summaries:
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
