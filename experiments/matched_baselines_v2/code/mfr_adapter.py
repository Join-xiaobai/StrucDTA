import importlib.util
import os
from pathlib import Path

import torch
import torch.nn as nn


def load_official_module(mfr_root: Path, dataset: str):
    module_path = mfr_root / ("Davis_model.py" if dataset == "davis" else "kiba_model.py")
    spec = importlib.util.spec_from_file_location(f"official_mfr_{dataset}", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load official MFR-DTA module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    spec.loader.exec_module(module)
    if visible_devices is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices
    return module


class MFRDTAAdapter(nn.Module):
    """Thin wrapper around the authors' released MFR-DTA Predictor."""

    def __init__(self, mfr_root: str | Path, dataset: str, device: torch.device):
        super().__init__()
        module = load_official_module(Path(mfr_root), dataset)
        module.device = device
        self.predictor = module.Predictor(
            None,
            module.ResMLP,
            module.Affine,
            75,
            15,
            9,
            3,
            3,
            2,
        )
        self.binding_loss = module.RWingLoss(om=1, ep=3, r=0.15)

    def forward(
        self,
        atom_features,
        smiles_tokens,
        adjacency,
        morgan,
        protein_words,
        protein_aae,
        binding_sites,
    ):
        prediction, response = self.predictor.forward(
            (
                atom_features,
                smiles_tokens,
                adjacency,
                morgan,
                protein_words,
                protein_aae,
            )
        )
        return prediction.squeeze(-1), response
