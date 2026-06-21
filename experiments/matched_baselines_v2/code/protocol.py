import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_outer_split(manifest_path: str | Path, n_rows: int) -> tuple[np.ndarray, np.ndarray, dict]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    train_idx = np.asarray(manifest["train_indices"], dtype=np.int64)
    test_idx = np.asarray(manifest["test_indices"], dtype=np.int64)
    if manifest["n_rows"] != n_rows:
        raise ValueError(f"Manifest rows={manifest['n_rows']} but CSV rows={n_rows}")
    if len(np.unique(train_idx)) != len(train_idx) or len(np.unique(test_idx)) != len(test_idx):
        raise ValueError("Duplicate indices found in outer split")
    if np.intersect1d(train_idx, test_idx).size:
        raise ValueError("Outer train and test sets overlap")
    if len(train_idx) + len(test_idx) != n_rows:
        raise ValueError("Outer split does not cover every row exactly once")
    return train_idx, test_idx, manifest


def make_inner_folds(
    outer_train_idx: np.ndarray,
    split: str,
    drug_ids: np.ndarray,
    protein_ids: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if split == "warm":
        iterator = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(outer_train_idx)
    elif split == "drug_cold":
        iterator = GroupKFold(n_splits=n_splits).split(
            outer_train_idx, groups=drug_ids[outer_train_idx]
        )
    elif split == "target_cold":
        iterator = GroupKFold(n_splits=n_splits).split(
            outer_train_idx, groups=protein_ids[outer_train_idx]
        )
    else:
        raise ValueError(f"Unknown split: {split}")

    folds = []
    for train_pos, val_pos in iterator:
        train_idx = outer_train_idx[np.asarray(train_pos)]
        val_idx = outer_train_idx[np.asarray(val_pos)]
        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError("Inner train and validation sets overlap")
        if split == "drug_cold":
            overlap = set(drug_ids[train_idx]) & set(drug_ids[val_idx])
            if overlap:
                raise ValueError("Drug identities overlap in drug-cold inner fold")
        if split == "target_cold":
            overlap = set(protein_ids[train_idx]) & set(protein_ids[val_idx])
            if overlap:
                raise ValueError("Target identities overlap in target-cold inner fold")
        folds.append((train_idx, val_idx))
    return folds


@dataclass
class FoldArrays:
    drug_embeddings: np.ndarray
    protein_embeddings: np.ndarray
    geometric_features: np.ndarray
    labels: np.ndarray


class FoldPreprocessor:
    def __init__(self) -> None:
        self.drug_nan_mean = None
        self.protein_nan_mean = None
        self.geo_nan_mean = None
        self.geo_scaler = None
        self.label_scaler = None
        self.min_positive = None
        self.label_lower_bound = None

    @staticmethod
    def _fit_nan_mean(values: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
        if values.shape[1] == 0:
            return np.empty((0,), dtype=np.float32)
        means = np.nanmean(values[train_idx], axis=0)
        return np.where(np.isnan(means), 0.0, means).astype(np.float32)

    @staticmethod
    def _fill_nan(values: np.ndarray, means: np.ndarray) -> np.ndarray:
        result = values.astype(np.float32, copy=True)
        if result.size and np.isnan(result).any():
            rows, cols = np.where(np.isnan(result))
            result[rows, cols] = means[cols]
        return result

    def fit_transform(
        self,
        drug_embeddings: np.ndarray,
        protein_embeddings: np.ndarray,
        geometric_features: np.ndarray,
        labels_raw: np.ndarray,
        train_idx: np.ndarray,
    ) -> FoldArrays:
        self.drug_nan_mean = self._fit_nan_mean(drug_embeddings, train_idx)
        self.protein_nan_mean = self._fit_nan_mean(protein_embeddings, train_idx)
        self.geo_nan_mean = self._fit_nan_mean(geometric_features, train_idx)

        drug = self._fill_nan(drug_embeddings, self.drug_nan_mean)
        protein = self._fill_nan(protein_embeddings, self.protein_nan_mean)
        geo = self._fill_nan(geometric_features, self.geo_nan_mean)
        if geo.shape[1]:
            self.geo_scaler = StandardScaler().fit(geo[train_idx])
            geo = self.geo_scaler.transform(geo).astype(np.float32)

        labels = labels_raw.astype(np.float64, copy=True)
        train_labels = labels[train_idx]
        positive = train_labels[train_labels > 0]
        if not len(positive):
            raise ValueError("Inner training labels contain no positive values")
        self.min_positive = float(np.min(positive))
        labels[labels == 0] = self.min_positive
        corrected_train = labels[train_idx]
        self.label_lower_bound = float(corrected_train.mean() - 3.0 * corrected_train.std())
        labels = np.maximum(labels, self.label_lower_bound)
        self.label_scaler = StandardScaler().fit(labels[train_idx].reshape(-1, 1))
        labels = self.label_scaler.transform(labels.reshape(-1, 1)).ravel().astype(np.float32)
        return FoldArrays(drug, protein, geo, labels)

    def inverse_labels(self, values: np.ndarray) -> np.ndarray:
        if self.label_scaler is None:
            raise RuntimeError("Preprocessor has not been fitted")
        return self.label_scaler.inverse_transform(np.asarray(values).reshape(-1, 1)).ravel()


class FenwickTree:
    def __init__(self, size: int) -> None:
        self.tree = np.zeros(size + 1, dtype=np.int64)

    def add(self, index: int, value: int = 1) -> None:
        index += 1
        while index < len(self.tree):
            self.tree[index] += value
            index += index & -index

    def prefix_sum(self, end: int) -> int:
        total = 0
        while end > 0:
            total += int(self.tree[end])
            end -= end & -end
        return total


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_true) < 2:
        return 1.0
    pred_values, pred_rank = np.unique(y_pred, return_inverse=True)
    order = np.argsort(y_true, kind="mergesort")
    tree = FenwickTree(len(pred_values))
    concordant = 0.0
    comparable = 0
    prior = 0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and y_true[order[end]] == y_true[order[start]]:
            end += 1
        group = order[start:end]
        for idx in group:
            rank = int(pred_rank[idx])
            lower = tree.prefix_sum(rank)
            equal = tree.prefix_sum(rank + 1) - lower
            concordant += lower + 0.5 * equal
            comparable += prior
        for idx in group:
            tree.add(int(pred_rank[idx]))
            prior += 1
        start = end
    return float(concordant / comparable) if comparable else 1.0


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    mse = mean_squared_error(y_true, y_pred)
    pearson = pearsonr(y_true, y_pred).statistic if len(y_true) > 1 else math.nan
    spearman = spearmanr(y_true, y_pred).statistic if len(y_true) > 1 else math.nan
    return {
        "mse": float(mse),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": float(pearson),
        "spearman": float(spearman),
        "ci": concordance_index(y_true, y_pred),
    }
