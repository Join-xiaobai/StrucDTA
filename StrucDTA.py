import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def knn_indices(x, k):
    with torch.no_grad():
        B, N, _ = x.shape
        k_use = min(k, N)
        dist = torch.cdist(x[:, :, :3], x[:, :, :3], p=2)
        _, idx = torch.topk(dist, k=k_use, dim=2, largest=False)
        if k_use < k:
            idx = torch.cat([idx, idx[:, :, -1:].expand(-1, -1, k - k_use)], dim=2)
    return idx.long()


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class LayerScale(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


# ✅ 改进 1: 使用更高效的 EdgeConv 变体（带残差 & LayerNorm）
class ResidualEdgeConv(nn.Module):
    def __init__(self, in_dim, out_dim, k=10, dropout=0.1):
        super().__init__()
        self.k = k
        # 注意：in_dim 是整个点的维度（含3D坐标）
        feat_dim = in_dim - 3  # 只取特征部分
        edge_in_dim = feat_dim * 2 + 3  # [feat_i, feat_j, pos_diff]

        self.mlp = nn.Sequential(
            nn.Linear(edge_in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            LayerScale(out_dim),
            DropPath(dropout)
        )
        self.proj_skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        B, N, C = x.shape
        assert C >= 3, "Point cloud must have at least 3D coordinates"
        k_use = min(self.k, N)
        idx = knn_indices(x, k_use)

        batch_idx = torch.arange(B, device=x.device).view(-1, 1, 1)
        idx_flat = (idx + batch_idx * N).view(-1)
        x_flat = x.view(B * N, C)
        x_j = torch.index_select(x_flat, 0, idx_flat).view(B, N, k_use, C)
        x_i = x.unsqueeze(2)  # [B, N, 1, C]

        coord_i, feat_i = x_i[..., :3], x_i[..., 3:]   # [B,N,1,3], [B,N,1,F]
        coord_j, feat_j = x_j[..., :3], x_j[..., 3:]   # [B,N,k,3], [B,N,k,F]

        feat_i = feat_i.expand(-1, -1, k_use, -1)      # [B,N,k,F]
        pos_diff = coord_j - coord_i                    # [B,N,k,3]

        edge_feat = torch.cat([feat_i, feat_j, pos_diff], dim=-1)  # [B,N,k, 2*F+3]
        F_edge = edge_feat.size(-1)

        # 动态初始化 MLP（只在第一次调用时）
        if self.mlp is None:
            self.mlp = nn.Sequential(
                nn.Linear(F_edge, self.out_dim),
                nn.LayerNorm(self.out_dim),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.out_dim, self.out_dim),
                LayerScale(self.out_dim),
                DropPath(self.dropout)
            ).to(x.device)

            # 初始化 skip connection
            if C != self.out_dim:
                self.proj_skip = nn.Linear(C, self.out_dim).to(x.device)
            else:
                self.proj_skip = nn.Identity()

        edge_feat = self.mlp(edge_feat.view(B * N * k_use, -1)).view(B, N, k_use, -1)
        edge_out = edge_feat.max(dim=2)[0]  # [B, N, out_dim]

        return edge_out + self.proj_skip(x)


# ✅ 改进 2: 统一特征维度 + 自适应填充（避免硬编码 pad）
class UnifiedPointCloudEncoder(nn.Module):
    def __init__(self, atom_feat_dim=10, aa_feat_dim=21, embed_dim=256, k=16, depth=3):
        super().__init__()
        self.feat_dim = max(atom_feat_dim, aa_feat_dim)
        self.atom_pad = nn.ConstantPad1d((0, self.feat_dim - atom_feat_dim), 0) if atom_feat_dim < self.feat_dim else nn.Identity()
        self.aa_pad = nn.ConstantPad1d((0, self.feat_dim - aa_feat_dim), 0) if aa_feat_dim < self.feat_dim else nn.Identity()

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 64),
            nn.GELU(),
            nn.Linear(64, self.feat_dim)
        )

        in_channels = 3 + self.feat_dim
        dims = [in_channels, 128, 256, embed_dim]
        self.convs = nn.ModuleList([
            ResidualEdgeConv(dims[i], dims[i+1], k=k, dropout=0.1)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_global = nn.Linear(embed_dim, embed_dim)

    def forward(self, drug_pc, prot_pc):
        # drug_pc: [B, N_d, 3 + atom_feat_dim]
        # prot_pc: [B, N_p, 3 + aa_feat_dim]
        B = drug_pc.size(0)

        # 分别处理并统一维度
        drug_coord, drug_feat = drug_pc[..., :3], drug_pc[..., 3:]
        prot_coord, prot_feat = prot_pc[..., :3], prot_pc[..., 3:]

        drug_feat = self.atom_pad(drug_feat)
        prot_feat = self.aa_pad(prot_feat)

        drug_pos_enc = self.pos_embed(drug_coord)
        prot_pos_enc = self.pos_embed(prot_coord)

        drug_x = torch.cat([drug_coord, drug_feat + drug_pos_enc], dim=-1)
        prot_x = torch.cat([prot_coord, prot_feat + prot_pos_enc], dim=-1)

        # 拼接后再送入网络（保留结构分离性）
        full_x = torch.cat([drug_x, prot_x], dim=1)  # [B, N, 3 + feat_dim]

        for conv in self.convs:
            full_x = conv(full_x)

        full_x = self.norm(full_x)
        global_feat = full_x.max(dim=1)[0]
        global_feat = self.proj_global(global_feat)

        return global_feat, full_x, drug_x.size(1)  # 返回 drug_len 用于后续分离


# ✅ 改进 3: 使用 Mamba 或 Linear Attention 替代部分 CrossAttention（可选）
# 此处保留 CrossAttention 但简化逻辑
class EfficientCrossAttn(nn.Module):
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True, dropout=0.1)

    def forward(self, query, kv):
        out, _ = self.attn(query, kv, kv)
        return out


class StrucDTA(nn.Module):
    def __init__(
        self,
        drug_dim=384,
        target_dim=1280,
        geo_dim=20,
        pc_embed_dim=256,
        fused_dim=512,
        atom_feat_dim=10,
        aa_feat_dim=21,
        num_queries=4,
        k=16,
        depth=3,
        dropout=0.2
    ):
        super().__init__()
        self.pc_encoder = UnifiedPointCloudEncoder(
            atom_feat_dim=atom_feat_dim,
            aa_feat_dim=aa_feat_dim,
            embed_dim=pc_embed_dim,
            k=k,
            depth=depth
        )

        self.drug_proj = nn.Sequential(nn.Linear(drug_dim, fused_dim // 2), nn.LayerNorm(fused_dim // 2))
        self.target_proj = nn.Sequential(nn.Linear(target_dim, fused_dim // 2), nn.LayerNorm(fused_dim // 2))

        if geo_dim > 0:
            self.geo_proj = nn.Sequential(
                nn.Linear(geo_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout)
            )
        else:
            self.geo_proj = None

        # Query-based interaction
        self.drug_query = nn.Parameter(torch.randn(1, num_queries, pc_embed_dim))
        self.target_query = nn.Parameter(torch.randn(1, num_queries, pc_embed_dim))
        self.drug_q_proj = nn.Linear(drug_dim, pc_embed_dim)
        self.target_q_proj = nn.Linear(target_dim, pc_embed_dim)

        self.drug_attn = EfficientCrossAttn(pc_embed_dim)
        self.target_attn = EfficientCrossAttn(pc_embed_dim)
        self.joint_attn = EfficientCrossAttn(pc_embed_dim)

        # Fusion head
        seq_dim = (fused_dim // 2) * 3  # concat + mult + diff
        pc_dim = pc_embed_dim * 4       # global + 3 attn feats
        geo_dim_out = 256 if geo_dim > 0 else 0
        fusion_in = seq_dim + pc_dim + geo_dim_out

        self.fusion_norm = nn.LayerNorm(fusion_in)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_in, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.reg_head = nn.Linear(512, 1)
        self.rank_head = nn.Linear(512, 1)

        # 初始化
        nn.init.zeros_(self.reg_head.bias)
        nn.init.zeros_(self.rank_head.bias)

    def forward(self, drug_pc, prot_pc, drug_emb, target_emb, geo_feat=None):
        """
        Inputs:
            drug_pc: [B, N_d, 3 + atom_feat_dim]
            prot_pc: [B, N_p, 3 + aa_feat_dim]
            drug_emb: [B, drug_dim]
            target_emb: [B, target_dim]
            geo_feat: [B, geo_dim] (optional)
        """
        B = drug_pc.size(0)

        # ✅ 关键：分开输入，内部统一 → 避免 Dataset 拼接导致的维度混乱
        pc_global, pc_feats, drug_len = self.pc_encoder(drug_pc, prot_pc)

        # 分离 drug/prot point features
        drug_feats = pc_feats[:, :drug_len]
        prot_feats = pc_feats[:, drug_len:]

        # Query construction
        dq = self.drug_query.expand(B, -1, -1) + self.drug_q_proj(drug_emb).unsqueeze(1)
        tq = self.target_query.expand(B, -1, -1) + self.target_q_proj(target_emb).unsqueeze(1)

        # Cross attention
        drug_summary = self.drug_attn(dq, drug_feats).mean(dim=1)
        target_summary = self.target_attn(tq, prot_feats).mean(dim=1)

        joint_q = (drug_summary + target_summary).unsqueeze(1)
        joint_summary = self.joint_attn(joint_q, pc_feats).squeeze(1)

        pc_enhanced = torch.cat([pc_global, drug_summary, target_summary, joint_summary], dim=-1)

        # Sequence interaction
        d_p = self.drug_proj(drug_emb)
        t_p = self.target_proj(target_emb)
        seq_inter = torch.cat([d_p, t_p, d_p * t_p], dim=-1)

        # Combine
        if self.geo_proj is not None:
            geo_e = self.geo_proj(geo_feat)
            combined = torch.cat([pc_enhanced, seq_inter, geo_e], dim=-1)
        else:
            combined = torch.cat([pc_enhanced, seq_inter], dim=-1)

        x = self.fusion_norm(combined)
        x = self.fusion_mlp(x)

        reg = self.reg_head(x).squeeze(-1)
        rank = self.rank_head(x).squeeze(-1)

        return reg, rank