from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.modules.batchnorm import _BatchNorm
from torch_geometric import nn as geometric_nn


class ColdDTATargetRepresentation(nn.Module):
    def __init__(self, vocab_size=26, embedding_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embedding_dim, 128, kernel_size=3)
        self.norm1 = nn.BatchNorm1d(128)
        self.conv2 = nn.Conv1d(128, 128, kernel_size=6)
        self.norm2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(128, 128, kernel_size=9)
        self.norm3 = nn.BatchNorm1d(128)
        self.pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, tokens):
        values = self.embedding(tokens).transpose(1, 2)
        values = self.norm1(F.relu(self.conv1(values)))
        values = self.norm2(F.relu(self.conv2(values)))
        values = self.norm3(F.relu(self.conv3(values)))
        return self.pool(values).squeeze(-1)


class NodeLevelBatchNorm(_BatchNorm):
    def __init__(self, num_features):
        super().__init__(num_features)

    def _check_input_dim(self, values):
        if values.dim() != 2:
            raise ValueError(f"Expected 2D node features, got {values.dim()}D")

    def forward(self, values):
        self._check_input_dim(values)
        factor = self.momentum if self.momentum is not None else 0.0
        if self.training and self.track_running_stats and self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)
            if self.momentum is None:
                factor = 1.0 / float(self.num_batches_tracked)
        return F.batch_norm(
            values,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            self.training or not self.track_running_stats,
            factor,
            self.eps,
        )


class GraphConvBn(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = geometric_nn.GraphConv(in_channels, out_channels)
        self.norm = NodeLevelBatchNorm(out_channels)

    def forward(self, graph):
        graph.x = F.relu(self.norm(self.conv(graph.x, graph.edge_index)))
        return graph


class DenseLayer(nn.Module):
    def __init__(self, input_features, growth_rate=32, bn_size=2):
        super().__init__()
        self.conv1 = GraphConvBn(input_features, growth_rate * bn_size)
        self.conv2 = GraphConvBn(growth_rate * bn_size, growth_rate)

    def forward(self, graph):
        if isinstance(graph.x, Tensor):
            graph.x = [graph.x]
        graph.x = torch.cat(graph.x, dim=1)
        return self.conv2(self.conv1(graph))


class DenseBlock(nn.ModuleDict):
    def __init__(self, num_layers, input_features, growth_rate=32, bn_size=2):
        super().__init__()
        for index in range(num_layers):
            self.add_module(
                f"layer{index + 1}",
                DenseLayer(input_features + index * growth_rate, growth_rate, bn_size),
            )

    def forward(self, graph):
        features = [graph.x]
        for layer in self.values():
            graph = layer(graph)
            features.append(graph.x)
            graph.x = features
        graph.x = torch.cat(graph.x, dim=1)
        return graph


class ColdDTAGraphDenseNet(nn.Module):
    def __init__(self, input_features=87, output_dim=128):
        super().__init__()
        layers = OrderedDict([("conv0", GraphConvBn(input_features, 32))])
        current_features = 32
        for index, num_layers in enumerate([8, 8, 8]):
            layers[f"block{index + 1}"] = DenseBlock(num_layers, current_features)
            current_features += num_layers * 32
            layers[f"transition{index + 1}"] = GraphConvBn(
                current_features, current_features // 2
            )
            current_features //= 2
        self.features = nn.Sequential(layers)
        self.output = nn.Linear(current_features, output_dim)

    def forward(self, graph):
        graph = self.features(graph)
        pooled = geometric_nn.global_mean_pool(graph.x, graph.batch)
        return self.output(pooled)


class DynamicFeatureFusion(nn.Module):
    def __init__(self, channels=128, reduction=4):
        super().__init__()
        hidden = channels // reduction
        self.attention1 = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.BatchNorm1d(channels),
        )
        self.attention2 = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.BatchNorm1d(channels),
        )

    def forward(self, drug, protein):
        weight1 = torch.sigmoid(self.attention1(drug + protein))
        fused = drug * weight1 + protein * (1.0 - weight1)
        weight2 = torch.sigmoid(self.attention2(fused))
        return drug * weight2 + protein * (1.0 - weight2)


class ColdDTA(nn.Module):
    """ColdDTA architecture adapted from the authors' released implementation."""

    def __init__(self):
        super().__init__()
        self.protein_encoder = ColdDTATargetRepresentation()
        self.ligand_encoder = ColdDTAGraphDenseNet()
        self.fusion = DynamicFeatureFusion()
        self.regressor = nn.Sequential(
            nn.Linear(128, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, graph):
        protein = self.protein_encoder(graph.target)
        drug = self.ligand_encoder(graph)
        return self.regressor(self.fusion(drug, protein)).squeeze(-1)


class CSDTA(nn.Module):
    """Released CS-DTA head over cached frozen ChemBERTa and ESM2 tokens."""

    def __init__(
        self,
        drug_hidden_size=384,
        protein_hidden_size=1280,
        hidden_size=1024,
        num_heads=8,
        dropout=0.1,
    ):
        super().__init__()
        self.drug_projection = nn.Linear(drug_hidden_size, hidden_size)
        self.protein_projection = nn.Linear(protein_hidden_size, hidden_size)
        self.cross_attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    @staticmethod
    def masked_mean(values, mask):
        weights = mask.unsqueeze(-1).to(values.dtype)
        return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def forward(self, drug_hidden, drug_mask, protein_hidden, protein_mask):
        drug = self.drug_projection(drug_hidden)
        protein = self.protein_projection(protein_hidden)
        attended, _ = self.cross_attention(
            drug,
            protein,
            protein,
            key_padding_mask=protein_mask == 0,
            need_weights=False,
        )
        pooled = self.masked_mean(attended, drug_mask > 0)
        return self.regressor(pooled).squeeze(-1)
