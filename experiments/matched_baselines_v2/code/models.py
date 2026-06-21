import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_add_pool, global_mean_pool


class EmbeddingFusionControl(nn.Module):
    def __init__(self, drug_dim: int, protein_dim: int, dropout: float = 0.2):
        super().__init__()
        self.drug = nn.Sequential(nn.Linear(drug_dim, 256), nn.LayerNorm(256), nn.GELU())
        self.protein = nn.Sequential(nn.Linear(protein_dim, 256), nn.LayerNorm(256), nn.GELU())
        self.head = nn.Sequential(
            nn.Linear(256 * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, drug_embedding, protein_embedding):
        drug = self.drug(drug_embedding)
        protein = self.protein(protein_embedding)
        return self.head(torch.cat([drug, protein, drug * protein], dim=-1)).squeeze(-1)


class DeepDTA(nn.Module):
    def __init__(
        self,
        drug_vocab_size: int,
        protein_vocab_size: int,
        embedding_dim: int = 128,
        filters: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.drug_embedding = nn.Embedding(drug_vocab_size, embedding_dim, padding_idx=0)
        self.protein_embedding = nn.Embedding(protein_vocab_size, embedding_dim, padding_idx=0)
        self.drug_conv = nn.Sequential(
            nn.Conv1d(embedding_dim, filters, 4),
            nn.ReLU(),
            nn.Conv1d(filters, filters * 2, 6),
            nn.ReLU(),
            nn.Conv1d(filters * 2, filters * 3, 8),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.protein_conv = nn.Sequential(
            nn.Conv1d(embedding_dim, filters, 4),
            nn.ReLU(),
            nn.Conv1d(filters, filters * 2, 8),
            nn.ReLU(),
            nn.Conv1d(filters * 2, filters * 3, 12),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(filters * 6, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

    def forward(self, drug_tokens, protein_tokens):
        drug = self.drug_embedding(drug_tokens).transpose(1, 2)
        protein = self.protein_embedding(protein_tokens).transpose(1, 2)
        drug = self.drug_conv(drug).squeeze(-1)
        protein = self.protein_conv(protein).squeeze(-1)
        return self.head(torch.cat([drug, protein], dim=-1)).squeeze(-1)


class TextCNNEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        filters: int = 64,
        kernels=(3, 5, 7),
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            nn.Conv1d(embedding_dim, filters, kernel_size) for kernel_size in kernels
        )

    def forward(self, tokens):
        values = self.embedding(tokens).transpose(1, 2)
        pooled = [
            F.adaptive_max_pool1d(F.relu(conv(values)), 1).squeeze(-1)
            for conv in self.convs
        ]
        return torch.cat(pooled, dim=-1)


class WideDTA(nn.Module):
    def __init__(
        self,
        drug_char_vocab_size: int,
        protein_char_vocab_size: int,
        drug_word_vocab_size: int,
        protein_word_vocab_size: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.drug_char = TextCNNEncoder(drug_char_vocab_size, filters=48, kernels=(4, 6, 8))
        self.drug_word = TextCNNEncoder(drug_word_vocab_size, filters=48, kernels=(3, 5, 7))
        self.protein_char = TextCNNEncoder(protein_char_vocab_size, filters=48, kernels=(8, 12, 16))
        self.protein_word = TextCNNEncoder(protein_word_vocab_size, filters=48, kernels=(3, 5, 7))
        width = 48 * 3 * 4
        self.head = nn.Sequential(
            nn.Linear(width, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 1),
        )

    def forward(self, drug_char, drug_word, protein_char, protein_word):
        features = torch.cat(
            [
                self.drug_char(drug_char),
                self.drug_word(drug_word),
                self.protein_char(protein_char),
                self.protein_word(protein_word),
            ],
            dim=-1,
        )
        return self.head(features).squeeze(-1)


class BilinearAttentionFusion(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.drug_proj = nn.Linear(feature_dim, feature_dim)
        self.protein_proj = nn.Linear(feature_dim, feature_dim)
        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim),
            nn.Sigmoid(),
        )

    def forward(self, drug, protein):
        drug_view = self.drug_proj(drug)
        protein_view = self.protein_proj(protein)
        interaction = drug_view * protein_view
        difference = torch.abs(drug_view - protein_view)
        fused = torch.cat([drug_view, protein_view, interaction, difference], dim=-1)
        gate = self.gate(fused)
        return torch.cat([drug_view, protein_view, gate * interaction, difference], dim=-1)


class HiFDTA(nn.Module):
    def __init__(
        self,
        drug_char_vocab_size: int,
        protein_char_vocab_size: int,
        drug_word_vocab_size: int,
        protein_word_vocab_size: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.drug_char = TextCNNEncoder(drug_char_vocab_size, filters=64, kernels=(4, 6, 8))
        self.drug_word = TextCNNEncoder(drug_word_vocab_size, filters=64, kernels=(3, 5, 7))
        self.protein_char = TextCNNEncoder(protein_char_vocab_size, filters=64, kernels=(8, 12, 16))
        self.protein_word = TextCNNEncoder(protein_word_vocab_size, filters=64, kernels=(3, 5, 7))
        branch_dim = 64 * 3 * 2
        self.drug_fc = nn.Sequential(nn.Linear(branch_dim, 256), nn.ReLU(), nn.Dropout(dropout))
        self.protein_fc = nn.Sequential(nn.Linear(branch_dim, 256), nn.ReLU(), nn.Dropout(dropout))
        self.fusion = BilinearAttentionFusion(256)
        self.head = nn.Sequential(
            nn.Linear(256 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, drug_char, drug_word, protein_char, protein_word):
        drug = self.drug_fc(torch.cat([self.drug_char(drug_char), self.drug_word(drug_word)], dim=-1))
        protein = self.protein_fc(
            torch.cat([self.protein_char(protein_char), self.protein_word(protein_word)], dim=-1)
        )
        return self.head(self.fusion(drug, protein)).squeeze(-1)


class DownsampledTokenEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 128,
        kernel_size: int = 5,
        pool_size: int = 4,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.pool = nn.MaxPool1d(pool_size, stride=pool_size)

    def forward(self, tokens):
        values = self.embedding(tokens).transpose(1, 2)
        values = self.pool(F.relu(self.conv(values)))
        return values.transpose(1, 2)


class MolTransDTA(nn.Module):
    def __init__(
        self,
        drug_char_vocab_size: int,
        protein_char_vocab_size: int,
        drug_word_vocab_size: int,
        protein_word_vocab_size: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.drug_char = DownsampledTokenEncoder(
            drug_char_vocab_size, hidden_dim=hidden_dim, kernel_size=5, pool_size=2
        )
        self.drug_word = DownsampledTokenEncoder(
            drug_word_vocab_size, hidden_dim=hidden_dim, kernel_size=3, pool_size=2
        )
        self.protein_char = DownsampledTokenEncoder(
            protein_char_vocab_size, hidden_dim=hidden_dim, kernel_size=9, pool_size=8
        )
        self.protein_word = DownsampledTokenEncoder(
            protein_word_vocab_size, hidden_dim=hidden_dim, kernel_size=5, pool_size=8
        )
        self.drug_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.protein_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.drug_to_protein = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.protein_to_drug = nn.MultiheadAttention(
            hidden_dim, num_heads=4, dropout=dropout, batch_first=True
        )
        self.norm_drug = nn.LayerNorm(hidden_dim)
        self.norm_protein = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, drug_char, drug_word, protein_char, protein_word):
        drug = self.drug_proj(
            torch.cat([self.drug_char(drug_char), self.drug_word(drug_word)], dim=-1)
        )
        protein = self.protein_proj(
            torch.cat(
                [self.protein_char(protein_char), self.protein_word(protein_word)],
                dim=-1,
            )
        )
        drug_context, _ = self.drug_to_protein(drug, protein, protein)
        protein_context, _ = self.protein_to_drug(protein, drug, drug)
        drug = self.norm_drug(drug + drug_context).mean(dim=1)
        protein = self.norm_protein(protein + protein_context).mean(dim=1)
        return self.head(
            torch.cat([drug, protein, drug * protein, torch.abs(drug - protein)], dim=-1)
        ).squeeze(-1)


class GraphDTAGIN(nn.Module):
    def __init__(self, atom_dim: int = 78, protein_vocab_size: int = 26, dropout: float = 0.2):
        super().__init__()
        hidden = 32
        convs = []
        norms = []
        in_dim = atom_dim
        for _ in range(5):
            mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            convs.append(GINConv(mlp))
            norms.append(nn.BatchNorm1d(hidden))
            in_dim = hidden
        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList(norms)
        self.graph_fc = nn.Linear(hidden, 128)
        self.protein_embedding = nn.Embedding(protein_vocab_size, 128, padding_idx=0)
        self.protein_conv = nn.Conv1d(128, 32, kernel_size=8)
        self.protein_pool = nn.AdaptiveMaxPool1d(1)
        self.protein_fc = nn.Linear(32, 128)
        self.head = nn.Sequential(
            nn.Linear(256, 1024),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, graph_batch, protein_tokens):
        x = graph_batch.x
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x, graph_batch.edge_index)))
        graph = global_add_pool(x, graph_batch.batch)
        graph = F.dropout(F.relu(self.graph_fc(graph)), p=0.2, training=self.training)
        protein = self.protein_embedding(protein_tokens).transpose(1, 2)
        protein = self.protein_pool(F.relu(self.protein_conv(protein))).squeeze(-1)
        protein = self.protein_fc(protein)
        return self.head(torch.cat([graph, protein], dim=-1)).squeeze(-1)


class VirtualNodeGraphDTA(nn.Module):
    def __init__(self, atom_dim: int = 78, protein_vocab_size: int = 26, dropout: float = 0.2):
        super().__init__()
        hidden = 64
        self.atom_proj = nn.Linear(atom_dim, hidden)
        self.virtual = nn.Parameter(torch.zeros(1, hidden))
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.virtual_updates = nn.ModuleList()
        for _ in range(4):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINConv(mlp))
            self.norms.append(nn.BatchNorm1d(hidden))
            self.virtual_updates.append(
                nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            )
        self.graph_fc = nn.Sequential(nn.Linear(hidden * 2, 256), nn.ReLU(), nn.Dropout(dropout))
        self.protein_embedding = nn.Embedding(protein_vocab_size, 128, padding_idx=0)
        self.protein_conv = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=8),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=12),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.protein_fc = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Dropout(dropout))
        self.fusion = BilinearAttentionFusion(256)
        self.head = nn.Sequential(
            nn.Linear(256 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, graph_batch, protein_tokens):
        x = F.relu(self.atom_proj(graph_batch.x))
        batch = graph_batch.batch
        virtual = self.virtual.expand(int(batch.max().item()) + 1, -1)
        for conv, norm, update in zip(self.convs, self.norms, self.virtual_updates):
            x = x + virtual[batch]
            x = F.relu(norm(conv(x, graph_batch.edge_index)))
            pooled = global_mean_pool(x, batch)
            virtual = virtual + update(torch.cat([virtual, pooled], dim=-1))
        graph_summary = global_mean_pool(x, batch)
        graph = self.graph_fc(torch.cat([graph_summary, virtual], dim=-1))
        protein = self.protein_embedding(protein_tokens).transpose(1, 2)
        protein = self.protein_conv(protein).squeeze(-1)
        protein = self.protein_fc(protein)
        return self.head(self.fusion(graph, protein)).squeeze(-1)
