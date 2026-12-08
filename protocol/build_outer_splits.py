"""Build independent outer manifests without touching existing split files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _split_train_validation(indices, fraction, seed):
    indices = list(indices)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    n_val = max(1, int(round(len(indices) * fraction)))
    return indices[n_val:], indices[:n_val]


def entity_holdout(df: pd.DataFrame, entity_col: str, n_splits: int, seed: int):
    entities = np.array(sorted(df[entity_col].astype(str).unique()))
    order = np.arange(len(entities))
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    for outer, test_entity_idx in enumerate(np.array_split(order, n_splits), 1):
        test_entities = set(entities[test_entity_idx.tolist()])
        test_mask = df[entity_col].astype(str).isin(test_entities).to_numpy()
        test_indices = np.flatnonzero(test_mask).tolist()
        train_indices = np.flatnonzero(~test_mask).tolist()
        train_indices, val_indices = _split_train_validation(train_indices, 0.2, seed + outer)
        yield outer, train_indices, val_indices, test_indices, sorted(test_entities)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = config_path.parent
    output_root = root / config["output_root"] / "outer_manifests"
    output_root.mkdir(parents=True, exist_ok=True)
    for dataset_name, spec in config["datasets"].items():
        csv_path = root / spec["feature_csv"]
        if not csv_path.exists():
            print(f"SKIP {dataset_name}: missing {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        dataset_root = output_root / dataset_name
        dataset_root.mkdir(parents=True, exist_ok=True)
        for split_name, entity_col in (("drug_cold", spec["drug_id_column"]), ("target_cold", spec["protein_id_column"])):
            rows = []
            for outer, train_idx, val_idx, test_idx, test_entities in entity_holdout(
                df, entity_col, config["outer_splits"], config["seed"]
            ):
                rows.append({"outer_split": outer, "train_indices": train_idx, "validation_indices": val_idx,
                             "test_indices": test_idx, "held_out_entities": test_entities})
            (dataset_root / f"{split_name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        warm_rows = []
        indices = np.arange(len(df))
        order = indices.copy()
        np.random.default_rng(config["seed"]).shuffle(order)
        for outer, test_idx in enumerate(np.array_split(order, config["outer_splits"]), 1):
            test_set = set(test_idx.tolist())
            train_idx = [int(i) for i in indices if int(i) not in test_set]
            train_idx, val_idx = _split_train_validation(train_idx, 0.2, config["seed"] + outer)
            warm_rows.append({"outer_split": outer, "train_indices": train_idx, "validation_indices": val_idx,
                              "test_indices": test_idx.tolist()})
        (dataset_root / "warm.json").write_text(json.dumps(warm_rows, indent=2), encoding="utf-8")
        print(f"WROTE {dataset_name}: n={len(df)}")


if __name__ == "__main__":
    main()
