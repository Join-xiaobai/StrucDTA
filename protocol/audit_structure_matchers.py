"""Audit dataset protein-to-PDB matching without changing source files."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


def read_json_style(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text.startswith("{"):
        text = "{" + text
    if not text.endswith("}"):
        text += "}"
    return json.loads(text)


def davis_features(text: str):
    processed = text.lower().replace("-", " ").replace("_", " ").replace("(", " ").replace(")", " ")
    fragments = list({f.strip() for f in processed.split() if f.strip()})
    excluded = {"pdb", "phosphorylated", "nonphosphorylated", "kindom", "n", "c", "terminal", "pfalciparum", "mtuberculosis"}
    features = [f for f in fragments if len(f) >= 2 and f not in excluded]
    features.append(re.sub(r"[^a-zA-Z0-9]", "", text).lower())
    return set(features)


def normalize(text: str):
    return re.sub(r"[^a-zA-Z0-9]", "", text).lower()


def audit_davis(protein_file: Path, pdb_dir: Path):
    proteins = list(read_json_style(protein_file).keys())
    pdbs = sorted(p.name for p in pdb_dir.glob("*.pdb"))
    used = set()
    rows = []
    for protein in proteins:
        pf = davis_features(protein)
        best, best_score = None, 0
        for pdb in pdbs:
            if pdb in used:
                continue
            score = len(pf & davis_features(pdb))
            if score > best_score:
                best, best_score = pdb, score
        if best is not None and best_score >= 1:
            used.add(best)
            rows.append({"protein_id": protein, "pdb_file": best, "match_type": "feature", "feature_overlap": best_score})
        else:
            rows.append({"protein_id": protein, "pdb_file": None, "match_type": "unmatched_before_fallback", "feature_overlap": 0})
    remaining = [p for p in pdbs if p not in used]
    fallback_rows = [r for r in rows if r["pdb_file"] is None]
    for row, pdb in zip(fallback_rows, remaining):
        row["pdb_file"] = pdb
        row["match_type"] = "order_fallback"
    return {"dataset": "davis", "protein_count": len(proteins), "pdb_count": len(pdbs), "rows": rows,
            "feature_matches": sum(r["match_type"] == "feature" for r in rows),
            "order_fallback_matches": sum(r["match_type"] == "order_fallback" for r in rows),
            "unmatched": sum(r["pdb_file"] is None for r in rows)}


def audit_kiba(protein_file: Path, pdb_dir: Path):
    proteins = list(read_json_style(protein_file).keys())
    pdbs = sorted(p.name for p in pdb_dir.glob("*.pdb"))
    exact = {normalize(Path(p).stem): p for p in pdbs}
    rows = []
    for protein in proteins:
        pdb = exact.get(normalize(protein))
        rows.append({"protein_id": protein, "pdb_file": pdb, "match_type": "normalized_exact" if pdb else "unmatched"})
    return {"dataset": "kiba", "protein_count": len(proteins), "pdb_count": len(pdbs), "rows": rows,
            "normalized_exact_matches": sum(r["pdb_file"] is not None for r in rows),
            "unmatched": sum(r["pdb_file"] is None for r in rows)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="point_cloud_model root")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    reports = [
        audit_davis(root / "data/dta/davis/proteins.txt", root / "data/dta/davis/prot_3d_for_Davis"),
        audit_kiba(root / "data/dta/kiba/proteins.txt", root / "data/dta/kiba/prot_3d_for_KIBA"),
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for report in reports:
        summary = {k: v for k, v in report.items() if k != "rows"}
        print(json.dumps(summary))
    print(output)


if __name__ == "__main__":
    main()
