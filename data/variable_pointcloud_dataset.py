"""Variable-length point-cloud dataset and E1 coordinate transformations."""

from __future__ import annotations

import os
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def _fps(points: torch.Tensor, count: int) -> torch.Tensor:
    if points.shape[0] <= count:
        return points
    coords = points[:, :3]
    chosen = torch.zeros(count, dtype=torch.long)
    distances = torch.full((coords.shape[0],), float("inf"), dtype=coords.dtype)
    farthest = torch.tensor(0, dtype=torch.long)
    for i in range(count):
        chosen[i] = farthest
        centroid = coords[farthest]
        distances = torch.minimum(distances, ((coords - centroid) ** 2).sum(dim=1))
        farthest = distances.argmax()
    return points[chosen]


def _sample(points: torch.Tensor, max_points: Optional[int], sampler: str, generator: torch.Generator) -> torch.Tensor:
    if max_points is None or points.shape[0] <= max_points:
        return points
    if sampler == "fps":
        return _fps(points, max_points)
    indices = torch.randperm(points.shape[0], generator=generator)[:max_points]
    return points[indices]


def transform_coordinates(drug: torch.Tensor, protein: torch.Tensor, variant: str,
                           generator: torch.Generator):
    if variant == "semantic_only":
        drug = torch.zeros_like(drug)
        protein = torch.zeros_like(protein)
    elif variant == "attributes_only":
        drug = drug.clone()
        protein = protein.clone()
        drug[:, :3] = 0.0
        protein[:, :3] = 0.0
    elif variant == "geometry_descriptors_only":
        drug = torch.zeros_like(drug)
        protein = torch.zeros_like(protein)
    elif variant == "random_coordinates":
        drug = drug.clone()
        protein = protein.clone()
        for points in (drug, protein):
            scale = points[:, :3].std(dim=0).clamp_min(1e-3)
            points[:, :3] = torch.randn(points[:, :3].shape, generator=generator) * scale
    elif variant == "shuffled_coordinates":
        drug = drug.clone()
        protein = protein.clone()
        drug[:, :3] = drug[torch.randperm(drug.shape[0], generator=generator), :3]
        protein[:, :3] = protein[torch.randperm(protein.shape[0], generator=generator), :3]
    elif variant in {"true_coordinates", "full_model"}:
        pass
    else:
        raise ValueError(f"Unknown coordinate variant: {variant}")
    return drug, protein


class VariablePointCloudDataset(Dataset):
    def __init__(self, feature_csv: str, point_cloud_dir: str, label_column: str = "affinity",
                 drug_id_column: str = "drug_id", protein_id_column: str = "protein_id",
                 indices: Optional[Iterable[int]] = None, drug_max_points: Optional[int] = 64,
                 protein_max_points: Optional[int] = 960, sampler: str = "random",
                 coordinate_variant: str = "full_model", seed: int = 42, stats: Optional[dict] = None):
        self.df = pd.read_csv(feature_csv)
        self.point_cloud_dir = point_cloud_dir
        self.label_column = label_column
        self.drug_id_column = drug_id_column
        self.protein_id_column = protein_id_column
        self.indices = list(range(len(self.df))) if indices is None else list(indices)
        self.drug_max_points = drug_max_points
        self.protein_max_points = protein_max_points
        self.sampler = sampler
        self.coordinate_variant = coordinate_variant
        self.generator = torch.Generator().manual_seed(seed)
        self.stats = stats or {}
        self.drug_columns = sorted(c for c in self.df.columns if c.startswith("emb_drug_"))
        self.protein_columns = sorted(c for c in self.df.columns if c.startswith("emb_target_"))
        excluded = {label_column, drug_id_column, protein_id_column, *self.drug_columns, *self.protein_columns}
        self.geo_columns = [c for c in self.df.columns if c not in excluded and pd.api.types.is_numeric_dtype(self.df[c])]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        row_index = self.indices[item]
        row = self.df.iloc[row_index]
        drug_id, protein_id = str(row[self.drug_id_column]).strip(), str(row[self.protein_id_column]).strip()
        path = os.path.join(self.point_cloud_dir, f"{drug_id}_{protein_id}.npz")
        with np.load(path) as data:
            drug_pos = torch.as_tensor(data["drug_pos"], dtype=torch.float32)
            drug_feat = torch.as_tensor(data["drug_x"], dtype=torch.float32)
            protein_pos = torch.as_tensor(data["protein_pos"], dtype=torch.float32)
            protein_feat = torch.as_tensor(data["protein_x"], dtype=torch.float32)
        drug_n = min(drug_pos.shape[0], drug_feat.shape[0])
        protein_n = min(protein_pos.shape[0], protein_feat.shape[0])
        drug = torch.cat([drug_pos[:drug_n], drug_feat[:drug_n]], dim=-1)
        protein = torch.cat([protein_pos[:protein_n], protein_feat[:protein_n]], dim=-1)
        drug = _sample(drug, self.drug_max_points, self.sampler, self.generator)
        protein = _sample(protein, self.protein_max_points, self.sampler, self.generator)
        drug, protein = transform_coordinates(drug, protein, self.coordinate_variant, self.generator)
        geo_feat = torch.as_tensor(self._geo_values(row), dtype=torch.float32) if self.geo_columns else torch.empty(0)
        if self.coordinate_variant not in {"geometry_descriptors_only", "full_model"}:
            geo_feat = torch.zeros_like(geo_feat)
        return {
            "drug_pc": drug,
            "protein_pc": protein,
            "drug_emb": torch.as_tensor(row[self.drug_columns].to_numpy(dtype=np.float32)),
            "target_emb": torch.as_tensor(row[self.protein_columns].to_numpy(dtype=np.float32)),
            "geo_feat": geo_feat,
            "affinity": torch.tensor(self._label_value(row), dtype=torch.float32),
            "row_index": torch.tensor(row_index, dtype=torch.long),
        }

    def _label_value(self, row):
        value = float(row[self.label_column])
        mean, std = self.stats.get("label_mean", 0.0), self.stats.get("label_std", 1.0)
        return (value - mean) / max(std, 1e-6)

    def _geo_values(self, row):
        values = row[self.geo_columns].to_numpy(dtype=np.float32)
        if self.stats.get("geo_mean") is not None:
            values = (values - self.stats["geo_mean"]) / np.maximum(self.stats["geo_std"], 1e-6)
        return values


def variable_pointcloud_collate(batch):
    def pad(key: str):
        values = [item[key] for item in batch]
        max_len = max(value.shape[0] for value in values)
        width = values[0].shape[1]
        result = torch.zeros(len(values), max_len, width, dtype=values[0].dtype)
        mask = torch.zeros(len(values), max_len, dtype=torch.bool)
        for i, value in enumerate(values):
            result[i, :value.shape[0]] = value
            mask[i, :value.shape[0]] = True
        return result, mask

    drug_pc, drug_mask = pad("drug_pc")
    protein_pc, protein_mask = pad("protein_pc")
    return {
        "drug_pc": drug_pc, "protein_pc": protein_pc,
        "drug_mask": drug_mask, "protein_mask": protein_mask,
        "drug_emb": torch.stack([x["drug_emb"] for x in batch]),
        "target_emb": torch.stack([x["target_emb"] for x in batch]),
        "geo_feat": torch.stack([x["geo_feat"] for x in batch]),
        "affinity": torch.stack([x["affinity"] for x in batch]),
        "row_index": torch.stack([x["row_index"] for x in batch]),
    }
