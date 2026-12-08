#!/usr/bin/env python3
"""Build an independent human-kinase BindingDB external benchmark.

The BindingDB archive is read directly from its ZIP member so the 9 GB
uncompressed TSV is never materialized on disk. Drug and protein overlap with
Davis/KIBA is removed using canonical SMILES/InChIKey and normalized sequence
hashes, respectively.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from rdkit import Chem


BASE = Path("/root/autodl-tmp/strucdta_bindingdb_external")
ARCHIVE = BASE / "BindingDB_All_202611_tsv.zip"
OUT_ALL = BASE / "bindingdb_kinase_external_all.csv"
OUT_TEST = BASE / "bindingdb_kinase_external_test.csv"
SUMMARY = BASE / "filter_summary.json"
KINASE_TSV = BASE / "human_reviewed_protein_kinases.tsv"

DATASETS = {
    "davis": Path("/root/me/point_cloud_model/data_preprocessing/davis/dta_features.csv"),
    "kiba": Path("/root/me/point_cloud_model/data_preprocessing/kiba/dta_features.csv"),
}

VALUE_RE = re.compile(r"^\s*(?:=\s*)?([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*$")
AFFINITY_COLUMNS = (("IC50 (nM)", "IC50"), ("Ki (nM)", "Ki"), ("Kd (nM)", "Kd"))


def normalized_sequence(value: str) -> str:
    return re.sub(r"[^A-Z]", "", (value or "").upper())


def sequence_key(value: str) -> str:
    seq = normalized_sequence(value)
    return hashlib.sha256(seq.encode()).hexdigest() if seq else ""


def canonical_smiles(value: str) -> str:
    if not value:
        return ""
    mol = Chem.MolFromSmiles(value)
    return Chem.MolToSmiles(mol, canonical=True) if mol is not None else ""


def exact_value(value: str) -> float | None:
    match = VALUE_RE.match(value or "")
    if not match:
        return None
    number = float(match.group(1))
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def load_existing_exclusions() -> tuple[set[str], set[str], set[str], set[str]]:
    drug_smiles: set[str] = set()
    drug_inchikeys: set[str] = set()
    protein_ids: set[str] = set()
    protein_sequences: set[str] = set()
    for path in DATASETS.values():
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                smi = canonical_smiles(row.get("smiles", ""))
                if smi:
                    drug_smiles.add(smi)
                protein_id = (row.get("protein_id") or "").strip()
                if protein_id:
                    protein_ids.add(protein_id)
                key = sequence_key(row.get("sequence", ""))
                if key:
                    protein_sequences.add(key)
    return drug_smiles, drug_inchikeys, protein_ids, protein_sequences


def download_kinase_accessions() -> set[str]:
    if not KINASE_TSV.exists():
        query = "(organism_id:9606) AND (reviewed:true) AND (keyword:KW-0418)"
        params = urllib.parse.urlencode({"query": query, "format": "tsv", "fields": "accession,protein_name"})
        url = "https://rest.uniprot.org/uniprotkb/stream?" + params
        with urllib.request.urlopen(url, timeout=120) as response, KINASE_TSV.open("wb") as handle:
            handle.write(response.read())
    accessions: set[str] = set()
    with KINASE_TSV.open(encoding="utf-8") as handle:
        next(handle, None)
        for line in handle:
            accession = line.split("\t", 1)[0].strip()
            if accession:
                accessions.add(accession)
    return accessions


def median(values: list[float]) -> float:
    values = sorted(values)
    middle = len(values) // 2
    return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2.0


def main() -> None:
    BASE.mkdir(parents=True, exist_ok=True)
    kinase_accessions = download_kinase_accessions()
    drug_smiles, _, protein_ids, protein_sequences = load_existing_exclusions()

    # key -> affinity type -> values and representative metadata
    grouped: dict[tuple[str, str], dict[str, object]] = {}
    counters = defaultdict(int)
    with zipfile.ZipFile(ARCHIVE) as archive:
        members = [name for name in archive.namelist() if name.endswith("BindingDB_All.tsv")]
        if len(members) != 1:
            raise RuntimeError(f"Expected one BindingDB_All.tsv member, found {members}")
        with archive.open(members[0]) as raw:
            text = (line.decode("utf-8", errors="replace") for line in raw)
            reader = csv.DictReader(text, delimiter="\t")
            for row in reader:
                counters["rows_scanned"] += 1
                organism = (row.get("Target Source Organism According to Curator or DataSource") or "").lower()
                if "homo sapiens" not in organism:
                    continue
                counters["human_rows"] += 1
                protein_id = (row.get("UniProt (SwissProt) Primary ID of Target Chain 1") or "").strip()
                if protein_id not in kinase_accessions:
                    continue
                chains = (row.get("Number of Protein Chains in Target (>1 implies a multichain complex)") or "").strip()
                if chains not in ("", "1"):
                    continue
                sequence = row.get("BindingDB Target Chain Sequence 1") or ""
                protein_seq_key = sequence_key(sequence)
                if not protein_seq_key:
                    continue
                counters["human_kinase_rows"] += 1
                smiles = row.get("Ligand SMILES") or ""
                canonical = canonical_smiles(smiles)
                if not canonical:
                    counters["invalid_smiles"] += 1
                    continue
                if canonical in drug_smiles or protein_id in protein_ids or protein_seq_key in protein_sequences:
                    counters["overlap_removed"] += 1
                    continue
                selected_type = None
                selected_value = None
                for column, affinity_type in AFFINITY_COLUMNS:
                    value = exact_value(row.get(column, ""))
                    if value is not None:
                        selected_type, selected_value = affinity_type, value
                        break
                if selected_value is None:
                    counters["no_exact_affinity"] += 1
                    continue
                key = (canonical, protein_id)
                if key not in grouped:
                    grouped[key] = {
                        "canonical_smiles": canonical,
                        "bindingdb_monomer_id": row.get("BindingDB MonomerID", ""),
                        "inchikey": row.get("Ligand InChI Key", ""),
                        "smiles": smiles,
                        "protein_id": protein_id,
                        "sequence": normalized_sequence(sequence),
                        "target_name": row.get("Target Name", ""),
                        "affinities": defaultdict(list),
                        "pdb_ids": row.get("PDB ID(s) of Target Chain 1", ""),
                    }
                grouped[key]["affinities"][selected_type].append(selected_value)

    records = []
    for item in grouped.values():
        affinities = item.pop("affinities")
        affinity_type = next((name for name, _ in AFFINITY_COLUMNS if name in affinities), None)
        # AFFINITY_COLUMNS stores display names in the first slot; normalize below.
        if affinity_type is None:
            affinity_type = next(iter(affinities))
        values = affinities[affinity_type]
        affinity_nM = median(values)
        record = dict(item)
        record["affinity_type"] = affinity_type
        record["affinity_nM"] = affinity_nM
        record["pAffinity"] = -math.log10(affinity_nM * 1e-9)
        record["n_measurements"] = len(values)
        records.append(record)

    records.sort(key=lambda row: (row["protein_id"], row["canonical_smiles"], row["bindingdb_monomer_id"]))
    fields = ["bindingdb_monomer_id", "inchikey", "smiles", "canonical_smiles", "protein_id", "target_name", "sequence", "affinity_type", "affinity_nM", "pAffinity", "n_measurements", "pdb_ids"]
    with OUT_ALL.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    # Cap at 10,000 while retaining deterministic coverage across targets.
    if len(records) > 10000:
        by_target = defaultdict(list)
        for record in records:
            by_target[record["protein_id"]].append(record)
        quota = max(1, 10000 // len(by_target))
        selected = [row for target in sorted(by_target) for row in by_target[target][:quota]]
        selected_keys = {(row["protein_id"], row["canonical_smiles"]) for row in selected}
        for row in records:
            if len(selected) >= 10000:
                break
            if (row["protein_id"], row["canonical_smiles"]) not in selected_keys:
                selected.append(row)
                selected_keys.add((row["protein_id"], row["canonical_smiles"]))
        test_records = selected
    else:
        test_records = records
    with OUT_TEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(test_records)

    counters.update({
        "kinase_accessions": len(kinase_accessions),
        "unique_external_pairs": len(records),
        "test_pairs": len(test_records),
        "unique_external_drugs": len({row["canonical_smiles"] for row in records}),
        "unique_external_proteins": len({row["protein_id"] for row in records}),
        "archive": str(ARCHIVE),
        "kinase_list": str(KINASE_TSV),
    })
    SUMMARY.write_text(json.dumps(dict(counters), indent=2), encoding="utf-8")
    print(json.dumps(dict(counters), indent=2))


if __name__ == "__main__":
    main()
