"""Build a deterministic Davis/KIBA protein-PDB map with no order fallback."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


def read_json_style(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text.startswith("{"):
        text = "{" + text + "}"
    return json.loads(text)


def normalize(text):
    return re.sub(r"[^a-zA-Z0-9]", "", text).lower()


def protein_core(text):
    match = re.search(r"\(([^)]*)\)", text)
    return normalize(match.group(1)) if match else ""


def build_davis_map(protein_ids, pdb_files):
    by_full = {}
    for pdb in pdb_files:
        by_full.setdefault(normalize(Path(pdb).stem), []).append(pdb)
    rows, used = [], set()
    unresolved = []
    for protein in protein_ids:
        exact = [p for p in by_full.get(normalize(protein), []) if p not in used]
        if len(exact) == 1:
            chosen, match_type = exact[0], "normalized_exact"
        else:
            core = protein_core(protein)
            base = normalize(protein.rstrip("p"))
            candidates = [p for p in pdb_files if p not in used and
                          ((core and core in normalize(Path(p).stem)) or
                           (not core and base in normalize(Path(p).stem)))]
            if protein.endswith("p"):
                phosphorylated = [p for p in candidates if "phosphorylated" in p.lower()]
                if len(phosphorylated) == 1:
                    candidates = phosphorylated
            elif candidates:
                non_phosphorylated = [p for p in candidates if "nonphosphorylated" in p.lower()]
                if len(non_phosphorylated) == 1:
                    candidates = non_phosphorylated
            if len(candidates) == 1:
                chosen, match_type = candidates[0], "mutation_or_state_exact"
            else:
                chosen, match_type = None, "unresolved"
        if chosen is None:
            unresolved.append({"protein_id": protein, "candidates": candidates if 'candidates' in locals() else []})
            continue
        used.add(chosen)
        rows.append({"protein_id": protein, "pdb_file": chosen, "match_type": match_type})
    return rows, unresolved


def build_kiba_map(protein_ids, pdb_files):
    by_full = {normalize(Path(p).stem): p for p in pdb_files}
    rows, unresolved = [], []
    for protein in protein_ids:
        chosen = by_full.get(normalize(protein))
        if chosen is None:
            unresolved.append({"protein_id": protein, "candidates": []})
        else:
            rows.append({"protein_id": protein, "pdb_file": chosen, "match_type": "normalized_exact"})
    return rows, unresolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    jobs = [
        ("davis", root / "data/dta/davis/proteins.txt", root / "data/dta/davis/prot_3d_for_Davis", build_davis_map),
        ("kiba", root / "data/dta/kiba/proteins.txt", root / "data/dta/kiba/prot_3d_for_KIBA", build_kiba_map),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, protein_file, pdb_dir, builder in jobs:
        proteins = list(read_json_style(protein_file).keys())
        pdb_files = sorted(p.name for p in pdb_dir.glob("*.pdb"))
        rows, unresolved = builder(proteins, pdb_files)
        report[name] = {"protein_count": len(proteins), "pdb_count": len(pdb_files),
                        "matched_count": len(rows), "unresolved_count": len(unresolved),
                        "rows": rows, "unresolved": unresolved}
        pd.DataFrame(rows).to_csv(output.parent / f"{name}_strict_structure_map.csv", index=False)
        print(name, report[name]["protein_count"], report[name]["matched_count"], report[name]["unresolved_count"])
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
