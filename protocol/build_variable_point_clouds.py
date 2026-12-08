"""Regenerate variable-length point clouds with deterministic structure mapping.

This script writes to a new output directory and never overwrites the original
fixed-size point clouds. Protein coordinates are full within-protein CA geometry;
no drug-protein pocket filtering is applied because the benchmark entities do
not share a co-complex coordinate frame.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import AllChem

ATOM_TYPES = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]
AA_TYPES = list("ACDEFGHIKLMNPQRSTVWY") + ["X"]
AA_MAP = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F", "GLY": "G",
    "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
    "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S", "THR": "T", "VAL": "V",
    "TRP": "W", "TYR": "Y",
}


def atom_feature(atom):
    symbol = atom.GetSymbol() if atom.GetSymbol() in ATOM_TYPES else "H"
    out = np.zeros(len(ATOM_TYPES), dtype=np.float32)
    out[ATOM_TYPES.index(symbol)] = 1.0
    return out


def drug_cloud(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles[:80]}")
    mol = Chem.AddHs(mol)
    status = AllChem.EmbedMolecule(mol, randomSeed=42)
    if status != 0:
        raise ValueError("RDKit conformer generation failed")
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        pass
    conformer = mol.GetConformer()
    coordinates, features = [], []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        position = conformer.GetAtomPosition(atom.GetIdx())
        coordinates.append([position.x, position.y, position.z])
        features.append(atom_feature(atom))
    return np.asarray(coordinates, dtype=np.float32), np.asarray(features, dtype=np.float32)


def protein_cloud(pdb_path: Path, max_residues: int = 960):
    structure = PDBParser(QUIET=True).get_structure("protein", str(pdb_path))
    model = next(structure.get_models())
    chains = []
    for chain in model.get_chains():
        residues = [r for r in chain.get_residues() if "CA" in r and r.get_resname() in AA_MAP]
        chains.append((len(residues), residues))
    if not chains:
        raise ValueError(f"no CA residues in {pdb_path.name}")
    residues = max(chains, key=lambda x: x[0])[1][:max_residues]
    coordinates, features = [], []
    for residue in residues:
        ca = residue["CA"].coord
        aa = AA_MAP.get(residue.get_resname(), "X")
        feat = np.zeros(len(AA_TYPES), dtype=np.float32)
        feat[AA_TYPES.index(aa)] = 1.0
        coordinates.append(ca.tolist())
        features.append(feat)
    return np.asarray(coordinates, dtype=np.float32), np.asarray(features, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["davis", "kiba"], required=True)
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--map-csv", required=True)
    parser.add_argument("--max-residues", type=int, default=960)
    args = parser.parse_args()

    root = Path(args.project_root)
    output_root = Path(args.output_root)
    csv_path = root / f"data_preprocessing/{args.dataset}/dta_features.csv"
    point_output = output_root / args.dataset / "point_cloud"
    point_output.mkdir(parents=True, exist_ok=True)
    pdb_dir = root / ("data/dta/davis/prot_3d_for_Davis" if args.dataset == "davis" else "data/dta/kiba/prot_3d_for_KIBA")
    mapping = pd.read_csv(args.map_csv).set_index("protein_id")["pdb_file"].to_dict()
    df = pd.read_csv(csv_path, usecols=["drug_id", "protein_id", "smiles", "sequence"])
    df["drug_id"] = df["drug_id"].astype(str)
    df["protein_id"] = df["protein_id"].astype(str)
    drugs = df.drop_duplicates("drug_id").set_index("drug_id")
    proteins = df.drop_duplicates("protein_id").set_index("protein_id")

    drug_cache, protein_cache = {}, {}
    failures = []
    for drug_id, row in drugs.iterrows():
        try:
            drug_cache[drug_id] = drug_cloud(str(row["smiles"]))
        except Exception as exc:
            failures.append({"kind": "drug", "id": drug_id, "error": repr(exc)})
    for protein_id, pdb_file in mapping.items():
        try:
            protein_cache[protein_id] = protein_cloud(pdb_dir / str(pdb_file), args.max_residues)
        except Exception as exc:
            failures.append({"kind": "protein", "id": protein_id, "error": repr(exc)})

    written, skipped = 0, 0
    for row in df.drop_duplicates(["drug_id", "protein_id"]).itertuples(index=False):
        drug_id, protein_id = str(row.drug_id), str(row.protein_id)
        out = point_output / f"{drug_id}_{protein_id}.npz"
        if drug_id not in drug_cache or protein_id not in protein_cache:
            skipped += 1
            continue
        drug_pos, drug_x = drug_cache[drug_id]
        protein_pos, protein_x = protein_cache[protein_id]
        np.savez_compressed(out, drug_pos=drug_pos, drug_x=drug_x, protein_pos=protein_pos,
                            protein_x=protein_x, pdb_file=np.asarray(mapping[protein_id]))
        written += 1
    valid_drugs = set(drug_cache)
    valid_proteins = set(protein_cache)
    filtered_df = df[df["drug_id"].isin(valid_drugs) & df["protein_id"].isin(valid_proteins)].copy()
    filtered_csv = output_root / args.dataset / "variable_features.csv"
    filtered_df.to_csv(filtered_csv, index=False)
    summary = {"dataset": args.dataset, "unique_drugs": len(drugs), "unique_proteins": len(proteins),
               "unique_pairs": int(df.drop_duplicates(["drug_id", "protein_id"]).shape[0]),
               "written": written, "skipped": skipped, "filtered_interactions": int(len(filtered_df)),
               "filtered_csv": str(filtered_csv), "failures": failures, "output_root": str(output_root)}
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / args.dataset / "variable_point_cloud_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}))
    if failures:
        print("failures", len(failures), failures[:10])


if __name__ == "__main__":
    main()
