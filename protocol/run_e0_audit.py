"""Audit dataset counts, point-cloud coverage, and structural manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def audit_dataset(name: str, spec: dict, root: Path) -> dict:
    csv_path = root / spec["feature_csv"]
    if not csv_path.exists():
        return {"dataset": name, "status": "missing_feature_csv", "feature_csv": str(csv_path)}
    df = pd.read_csv(csv_path)
    drug_col, protein_col = spec["drug_id_column"], spec["protein_id_column"]
    result = {
        "dataset": name,
        "status": "ok",
        "interaction_count": int(len(df)),
        "drug_count": int(df[drug_col].astype(str).nunique()),
        "protein_count": int(df[protein_col].astype(str).nunique()),
        "missing_values_by_column": {k: int(v) for k, v in df.isna().sum().items() if int(v)},
    }
    pc_dir = root / spec["point_cloud_dir"]
    if pc_dir.exists():
        pairs = df[[drug_col, protein_col]].astype(str).drop_duplicates()
        present = [pc_dir / f"{d}_{p}.npz" for d, p in pairs.itertuples(index=False, name=None)]
        present_count = sum(p.exists() for p in present)
        result["unique_interaction_pairs"] = int(len(pairs))
        result["point_cloud_pairs_present"] = int(present_count)
        result["point_cloud_pair_coverage"] = float(present_count / max(1, len(present)))
    else:
        result["point_cloud_status"] = "missing_directory"
    manifest = root / spec["structure_manifest"]
    if manifest.exists():
        mf = pd.read_csv(manifest)
        result["structure_manifest_rows"] = int(len(mf))
        result["structure_manifest_columns"] = list(mf.columns)
        result["structure_manifest_missing"] = {k: int(v) for k, v in mf.isna().sum().items() if int(v)}
        for col in (drug_col, protein_col):
            if col in mf:
                result[f"manifest_{col}_count"] = int(mf[col].astype(str).nunique())
    else:
        result["structure_manifest_status"] = "missing_manifest"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parent
    reports = [audit_dataset(name, spec, root) for name, spec in config["datasets"].items()]
    out_dir = root / config["output_root"] / "e0_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "dataset_audit.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(report_path)
    for report in reports:
        print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
