"""CPU smoke test for the redesigned masked model and split writer."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from models.strucdta_variable import StrucDTAVariable  # noqa: E402


def main():
    torch.manual_seed(42)
    model = StrucDTAVariable(drug_dim=8, target_dim=12, geo_dim=4, atom_feat_dim=5, aa_feat_dim=6,
                             pc_embed_dim=32, fused_dim=32, num_queries=2)
    drug = torch.randn(3, 7, 8)
    protein = torch.randn(3, 11, 9)
    drug_mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1] * 7, [1, 1, 0, 0, 0, 0, 0]], dtype=torch.bool)
    protein_mask = torch.tensor([[1] * 11, [1] * 8 + [0] * 3, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.bool)
    reg, rank = model(drug, protein, drug_mask, protein_mask, torch.randn(3, 8), torch.randn(3, 12), torch.randn(3, 4))
    assert reg.shape == (3,) and rank.shape == (3,)
    assert torch.isfinite(reg).all() and torch.isfinite(rank).all()
    print("smoke test passed", tuple(reg.shape), tuple(rank.shape))


if __name__ == "__main__":
    main()
