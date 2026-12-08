"""Mask-aware, separate drug/protein point-cloud StrucDTA redesign.

This module deliberately avoids absolute XYZ features. Coordinates are centered
per entity and edge features use relative unit directions, distances, and radial
basis values. The unit direction is used only as an optional local geometric
channel; the default invariant path uses distance/RBF and biochemical attributes.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn


def _masked_mean(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    weight = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = weight.sum(dim=dim).clamp_min(1.0)
    return (x * weight).sum(dim=dim) / denom


def _masked_max(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    fill = torch.finfo(x.dtype).min
    return x.masked_fill(~mask.unsqueeze(-1), fill).max(dim=dim).values


def _masked_knn(coords: Tensor, mask: Tensor, k: int) -> Tensor:
    """Return valid neighbor indices for padded coordinates."""
    bsz, n_points, _ = coords.shape
    distances = torch.cdist(coords, coords)
    valid_pair = mask[:, :, None] & mask[:, None, :]
    distances = distances.masked_fill(~valid_pair, float("inf"))
    k_use = min(max(1, k), n_points)
    return distances.topk(k=k_use, dim=-1, largest=False).indices


def _rbf(distances: Tensor, n_basis: int = 16, cutoff: float = 20.0) -> Tensor:
    centers = torch.linspace(0.0, cutoff, n_basis, device=distances.device, dtype=distances.dtype)
    width = max(cutoff / max(1, n_basis - 1), 1e-6)
    return torch.exp(-((distances.unsqueeze(-1) - centers) / width) ** 2)


class InvariantEdgeBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, k: int = 16, dropout: float = 0.1):
        super().__init__()
        self.k = k
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_features * 2 + 16, out_features),
            nn.LayerNorm(out_features),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_features, out_features),
        )
        self.skip = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x: Tensor, coords: Tensor, mask: Tensor) -> Tensor:
        indices = _masked_knn(coords, mask, self.k)
        bsz, n_points, _ = x.shape
        batch = torch.arange(bsz, device=x.device)[:, None, None]
        flat_indices = (indices + batch * n_points).reshape(-1)
        neighbors = x.reshape(bsz * n_points, -1).index_select(0, flat_indices)
        neighbors = neighbors.reshape(bsz, n_points, indices.shape[-1], -1)
        center = x.unsqueeze(2).expand_as(neighbors)

        neighbor_coords = coords.reshape(bsz * n_points, 3).index_select(0, flat_indices).reshape(
            bsz, n_points, indices.shape[-1], 3
        )
        center_coords = coords.unsqueeze(2).expand_as(neighbor_coords)
        distances = (neighbor_coords - center_coords).norm(dim=-1)
        radial = _rbf(distances)
        edge = torch.cat([center, neighbors, radial], dim=-1)
        edge = self.edge_mlp(edge.reshape(-1, edge.shape[-1])).reshape(bsz, n_points, -1, self.edge_mlp[-1].out_features)
        aggregated = edge.max(dim=2).values
        out = aggregated + self.skip(x)
        return out.masked_fill(~mask.unsqueeze(-1), 0.0)


class SeparatePointCloudEncoder(nn.Module):
    def __init__(self, input_features: int, embed_dim: int = 256, k: int = 16, depth: int = 3):
        super().__init__()
        dims = [input_features, 128, 256, embed_dim]
        self.blocks = nn.ModuleList(
            [InvariantEdgeBlock(dims[i], dims[i + 1], k=k) for i in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.global_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, points: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
        coords = points[..., :3]
        features = points[..., 3:]
        center = _masked_mean(coords, mask, dim=1).unsqueeze(1)
        coords = coords - center
        x = features
        for block in self.blocks:
            x = block(x, coords, mask)
        tokens = self.norm(x).masked_fill(~mask.unsqueeze(-1), 0.0)
        pooled = self.global_proj(_masked_max(tokens, mask, dim=1))
        return pooled, tokens


class MaskedCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.1)

    def forward(self, queries: Tensor, tokens: Tensor, mask: Tensor) -> Tensor:
        return self.attn(queries, tokens, tokens, key_padding_mask=~mask)[0]


class StrucDTAVariable(nn.Module):
    """Separate drug/protein encoders with variable-length masked tokens."""

    def __init__(self, drug_dim=384, target_dim=1280, geo_dim=20, atom_feat_dim=10, aa_feat_dim=21,
                 pc_embed_dim=256, fused_dim=512, num_queries=4, dropout=0.2):
        super().__init__()
        self.drug_encoder = SeparatePointCloudEncoder(atom_feat_dim, pc_embed_dim)
        self.protein_encoder = SeparatePointCloudEncoder(aa_feat_dim, pc_embed_dim)
        self.drug_proj = nn.Sequential(nn.Linear(drug_dim, fused_dim // 2), nn.LayerNorm(fused_dim // 2))
        self.target_proj = nn.Sequential(nn.Linear(target_dim, fused_dim // 2), nn.LayerNorm(fused_dim // 2))
        self.drug_query = nn.Parameter(torch.randn(1, num_queries, pc_embed_dim))
        self.target_query = nn.Parameter(torch.randn(1, num_queries, pc_embed_dim))
        self.drug_q_proj = nn.Linear(drug_dim, pc_embed_dim)
        self.target_q_proj = nn.Linear(target_dim, pc_embed_dim)
        self.drug_attn = MaskedCrossAttention(pc_embed_dim)
        self.target_attn = MaskedCrossAttention(pc_embed_dim)
        self.joint_attn = MaskedCrossAttention(pc_embed_dim)
        self.geo_proj = nn.Sequential(nn.Linear(geo_dim, 256), nn.LayerNorm(256), nn.GELU()) if geo_dim else None

        seq_dim = (fused_dim // 2) * 3
        fusion_in = pc_embed_dim * 5 + seq_dim + (256 if geo_dim else 0)
        self.head = nn.Sequential(nn.LayerNorm(fusion_in), nn.Linear(fusion_in, 1024), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(1024, 512), nn.GELU(), nn.Dropout(dropout))
        self.reg_head = nn.Linear(512, 1)
        self.rank_head = nn.Linear(512, 1)

    def forward(self, drug_pc: Tensor, protein_pc: Tensor, drug_mask: Tensor, protein_mask: Tensor,
                drug_emb: Tensor, target_emb: Tensor, geo_feat: Optional[Tensor] = None):
        drug_global, drug_tokens = self.drug_encoder(drug_pc, drug_mask)
        protein_global, protein_tokens = self.protein_encoder(protein_pc, protein_mask)
        batch = drug_pc.shape[0]
        dq = self.drug_query.expand(batch, -1, -1) + self.drug_q_proj(drug_emb).unsqueeze(1)
        tq = self.target_query.expand(batch, -1, -1) + self.target_q_proj(target_emb).unsqueeze(1)
        drug_summary = self.drug_attn(dq, drug_tokens, drug_mask).mean(dim=1)
        protein_summary = self.target_attn(tq, protein_tokens, protein_mask).mean(dim=1)
        joint_tokens = torch.cat([drug_tokens, protein_tokens], dim=1)
        joint_mask = torch.cat([drug_mask, protein_mask], dim=1)
        joint_query = (drug_summary + protein_summary).unsqueeze(1)
        joint_summary = self.joint_attn(joint_query, joint_tokens, joint_mask).squeeze(1)
        pc_features = torch.cat([drug_global, protein_global, drug_summary, protein_summary, joint_summary], dim=-1)
        d_proj, t_proj = self.drug_proj(drug_emb), self.target_proj(target_emb)
        sequence_features = torch.cat([d_proj, t_proj, d_proj * t_proj], dim=-1)
        features = [pc_features, sequence_features]
        if self.geo_proj is not None:
            features.append(self.geo_proj(geo_feat))
        hidden = self.head(torch.cat(features, dim=-1))
        return self.reg_head(hidden).squeeze(-1), self.rank_head(hidden).squeeze(-1)
