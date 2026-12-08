"""Multi-scale E(3)-invariant gated StrucDTA architecture (precomputed static kNN/RBF fast path)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _masked_mean(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    weight = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = weight.sum(dim=dim).clamp_min(1.0)
    return (x * weight).sum(dim=dim) / denom


def _masked_max(x: Tensor, mask: Tensor, dim: int) -> Tensor:
    fill = torch.finfo(x.dtype).min
    return x.masked_fill(~mask.unsqueeze(-1), fill).max(dim=dim).values


def _rbf(distances: Tensor, n_basis: int = 16, cutoff: float = 15.0) -> Tensor:
    centers = torch.linspace(0.0, cutoff, n_basis, device=distances.device, dtype=distances.dtype)
    width = max(cutoff / max(1, n_basis - 1), 1e-6)
    return torch.exp(-((distances.unsqueeze(-1) - centers) / width) ** 2)


def _cosine_cutoff(distances: Tensor, cutoff: float) -> Tensor:
    return 0.5 * (torch.cos(math.pi * distances.clamp(0.0, cutoff) / cutoff) + 1.0) * (distances < cutoff).to(distances.dtype)


@torch.no_grad()
def precompute_entity_geometry(coords: Tensor, k: int, cutoff: float, shells: Tuple[float, float, float]):
    """Precompute E(3)-invariant per-node descriptors and static kNN graph ONCE per entity."""
    n_pts = coords.shape[0]
    centered = coords - coords.mean(dim=0, keepdim=True)
    dists = torch.cdist(centered, centered)  # [N, N]
    eye = torch.eye(n_pts, dtype=torch.bool, device=coords.device)
    non_self = ~eye

    # 5 local 3D invariants
    shell_vals = []
    for r_c in shells:
        w = _cosine_cutoff(dists, r_c) * non_self.to(dists.dtype)
        shell_vals.append(torch.log1p(w.sum(dim=-1)))

    k_inv = min(max(1, k), max(1, n_pts - 1))
    d_ns = dists.masked_fill(eye, float("inf"))
    if n_pts > 1:
        knn_d_inv = d_ns.topk(k=k_inv, dim=-1, largest=False).values
        knn_mean = knn_d_inv.mean(dim=-1) / shells[-1]
    else:
        knn_mean = torch.zeros(n_pts, dtype=coords.dtype)

    rad = centered.norm(dim=-1)
    rel_rad = rad / rad.mean().clamp_min(1.0)
    inv5 = torch.stack([shell_vals[0], shell_vals[1], shell_vals[2], knn_mean, rel_rad], dim=-1)  # [N, 5]

    # kNN indices & edge radial/envelope (padded to fixed k)
    k_use = min(k, n_pts)
    knn_vals, knn_idx = dists.topk(k=k_use, dim=-1, largest=False)  # [N, k_use]
    if k_use < k:
        pad_len = k - k_use
        knn_idx = torch.cat([knn_idx, torch.zeros(n_pts, pad_len, dtype=torch.long)], dim=-1)
        knn_vals = torch.cat([knn_vals, torch.full((n_pts, pad_len), float("inf"))], dim=-1)

    finite = torch.isfinite(knn_vals)
    safe_d = knn_vals.masked_fill(~finite, cutoff)
    radial = _rbf(safe_d, n_basis=16, cutoff=cutoff)  # [N, k, 16]
    env = _cosine_cutoff(safe_d, cutoff) * finite.to(coords.dtype)  # [N, k]
    return inv5.float(), knn_idx.long(), radial.float(), env.float(), finite.bool()


class GatedGeometricBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.node_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.geo_norm = nn.LayerNorm(dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(dim * 2 + 16, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.edge_gate = nn.Linear(dim * 2 + 16, 1)
        self.gamma_node = nn.Parameter(torch.full((dim,), 0.5))
        self.gamma_geo = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: Tensor, mask: Tensor, knn_idx: Optional[Tensor],
                knn_radial: Optional[Tensor], knn_env: Optional[Tensor],
                knn_valid: Optional[Tensor], use_geometry: bool = True) -> Tensor:
        x = x + self.gamma_node * self.node_ffn(x)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)

        if (not use_geometry) or (knn_idx is None):
            return x

        h = self.geo_norm(x)
        bsz, n_pts, dim = h.shape
        k = knn_idx.shape[-1]
        batch = torch.arange(bsz, device=h.device)[:, None, None]
        flat_idx = (knn_idx + batch * n_pts).reshape(-1)
        neighbors = h.reshape(bsz * n_pts, dim).index_select(0, flat_idx).reshape(bsz, n_pts, k, dim)
        center = h.unsqueeze(2).expand_as(neighbors)

        edge_in = torch.cat([center, neighbors - center, knn_radial], dim=-1)
        msg = self.edge_mlp(edge_in)
        attn_logits = self.edge_gate(edge_in).squeeze(-1).masked_fill(~knn_valid, -1e4)
        attn_w = F.softmax(attn_logits, dim=-1) * knn_env
        agg = (msg * attn_w.unsqueeze(-1)).sum(dim=2)

        x = x + self.gamma_geo * agg
        return x.masked_fill(~mask.unsqueeze(-1), 0.0)


class MultiScalePointCloudEncoder(nn.Module):
    def __init__(self, input_features: int, embed_dim: int = 192, depth: int = 2, dropout: float = 0.25):
        super().__init__()
        self.attr_in = nn.Sequential(
            nn.Linear(input_features, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.inv_in = nn.Sequential(
            nn.Linear(5, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.inv_gamma = nn.Parameter(torch.full((embed_dim,), 0.15))
        self.blocks = nn.ModuleList([GatedGeometricBlock(embed_dim, dropout=dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        self.global_proj = nn.Linear(embed_dim * 2, embed_dim)

    def forward(self, attrs: Tensor, mask: Tensor, inv5: Optional[Tensor], knn_idx: Optional[Tensor],
                knn_radial: Optional[Tensor], knn_env: Optional[Tensor], knn_valid: Optional[Tensor],
                use_geometry: bool = True) -> Tuple[Tensor, Tensor]:
        x = self.attr_in(attrs)
        if use_geometry and inv5 is not None:
            x = x + self.inv_gamma * self.inv_in(inv5)
        x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            x = block(x, mask, knn_idx, knn_radial, knn_env, knn_valid, use_geometry=use_geometry)
        tokens = self.norm(x).masked_fill(~mask.unsqueeze(-1), 0.0)
        pooled = self.global_proj(torch.cat([_masked_mean(tokens, mask, dim=1), _masked_max(tokens, mask, dim=1)], dim=-1))
        return pooled, tokens


class MaskedCrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int = 6, dropout: float = 0.15):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)

    def forward(self, queries: Tensor, tokens: Tensor, mask: Tensor) -> Tensor:
        return self.attn(queries, tokens, tokens, key_padding_mask=~mask)[0]


class StrucDTAGated(nn.Module):
    def __init__(self, drug_dim=384, target_dim=1280, geo_dim=20, atom_feat_dim=10, aa_feat_dim=21,
                 pc_embed_dim=192, fused_dim=512, num_queries=4, dropout=0.25):
        super().__init__()
        self.pc_embed_dim = pc_embed_dim
        self.drug_encoder = MultiScalePointCloudEncoder(atom_feat_dim, pc_embed_dim, depth=2, dropout=dropout)
        self.protein_encoder = MultiScalePointCloudEncoder(aa_feat_dim, pc_embed_dim, depth=2, dropout=dropout)
        self.drug_proj = nn.Sequential(nn.Linear(drug_dim, fused_dim // 2), nn.LayerNorm(fused_dim // 2), nn.GELU())
        self.target_proj = nn.Sequential(nn.Linear(target_dim, fused_dim // 2), nn.LayerNorm(fused_dim // 2), nn.GELU())
        self.drug_query = nn.Parameter(torch.randn(1, num_queries, pc_embed_dim) * 0.02)
        self.target_query = nn.Parameter(torch.randn(1, num_queries, pc_embed_dim) * 0.02)
        self.drug_q_proj = nn.Linear(drug_dim, pc_embed_dim)
        self.target_q_proj = nn.Linear(target_dim, pc_embed_dim)
        self.drug_attn = MaskedCrossAttention(pc_embed_dim, heads=6, dropout=0.15)
        self.target_attn = MaskedCrossAttention(pc_embed_dim, heads=6, dropout=0.15)
        self.joint_attn = MaskedCrossAttention(pc_embed_dim, heads=6, dropout=0.15)
        self.geo_proj = nn.Sequential(nn.Linear(geo_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(dropout)) if geo_dim else None

        seq_dim = (fused_dim // 2) * 3
        fusion_in = pc_embed_dim * 5 + seq_dim + (192 if geo_dim else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, 768),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(768, 384),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(384, 1)
        self.rank_head = nn.Linear(384, 1)

    def forward(self, d_attr, p_attr, d_mask, p_mask,
                d_inv, d_idx, d_rad, d_env, d_val,
                p_inv, p_idx, p_rad, p_env, p_val,
                drug_emb, target_emb, geo_feat=None,
                use_geometry: bool = True, use_pointcloud: bool = True):
        batch = drug_emb.shape[0]
        if use_pointcloud:
            drug_global, drug_tokens = self.drug_encoder(d_attr, d_mask, d_inv, d_idx, d_rad, d_env, d_val, use_geometry=use_geometry)
            protein_global, protein_tokens = self.protein_encoder(p_attr, p_mask, p_inv, p_idx, p_rad, p_env, p_val, use_geometry=use_geometry)
            dq = self.drug_query.expand(batch, -1, -1) + self.drug_q_proj(drug_emb).unsqueeze(1)
            tq = self.target_query.expand(batch, -1, -1) + self.target_q_proj(target_emb).unsqueeze(1)
            drug_summary = self.drug_attn(dq, drug_tokens, d_mask).mean(dim=1)
            protein_summary = self.target_attn(tq, protein_tokens, p_mask).mean(dim=1)
            joint_tokens = torch.cat([drug_tokens, protein_tokens], dim=1)
            joint_mask = torch.cat([d_mask, p_mask], dim=1)
            joint_query = (drug_summary + protein_summary).unsqueeze(1)
            joint_summary = self.joint_attn(joint_query, joint_tokens, joint_mask).squeeze(1)
            pc_features = torch.cat([drug_global, protein_global, drug_summary, protein_summary, joint_summary], dim=-1)
        else:
            pc_features = torch.zeros(batch, self.pc_embed_dim * 5, device=drug_emb.device, dtype=drug_emb.dtype)

        d_proj, t_proj = self.drug_proj(drug_emb), self.target_proj(target_emb)
        sequence_features = torch.cat([d_proj, t_proj, d_proj * t_proj], dim=-1)
        features = [pc_features, sequence_features]
        if self.geo_proj is not None:
            features.append(self.geo_proj(geo_feat))
        hidden = self.head(torch.cat(features, dim=-1))
        return self.reg_head(hidden).squeeze(-1), self.rank_head(hidden).squeeze(-1)
