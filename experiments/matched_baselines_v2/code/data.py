from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data


DRUG_ALPHABET = "#%()+-./0123456789=@ABCDEFGHIKLMNOPRSTVXZ[]abcdefghilnopsr"
PROTEIN_ALPHABET = "ABCDEFGHIKLMNOPQRSTUVWXYZ"
DRUG_TOKEN = {char: idx + 1 for idx, char in enumerate(DRUG_ALPHABET)}
PROTEIN_TOKEN = {char: idx + 1 for idx, char in enumerate(PROTEIN_ALPHABET)}
COLDDTA_PROTEIN_TOKEN = {
    char: index + 1 for index, char in enumerate("ACBEDGFIHKMLONQPSRUTWVYXZ")
}

RDLogger.DisableLog("rdApp.warning")

MFR_AA_CLASS = {
    "H": "A", "R": "A", "K": "A",
    "D": "B", "E": "B", "N": "B", "Q": "B",
    "C": "C", "X": "C",
    "S": "D", "T": "D", "P": "D", "A": "D", "G": "D", "U": "D",
    "M": "E", "I": "E", "L": "E", "V": "E",
    "F": "F", "Y": "F", "W": "F",
}


def encode_text(text: str, vocabulary: dict[str, int], max_length: int) -> np.ndarray:
    encoded = np.zeros(max_length, dtype=np.int64)
    for position, char in enumerate(str(text)[:max_length]):
        encoded[position] = vocabulary.get(char, 0)
    return encoded


class EmbeddingDataset(Dataset):
    def __init__(self, indices, drug_embeddings, protein_embeddings, labels):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.drug_embeddings = drug_embeddings
        self.protein_embeddings = protein_embeddings
        self.labels = labels

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        return (
            torch.from_numpy(self.drug_embeddings[idx]),
            torch.from_numpy(self.protein_embeddings[idx]),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            idx,
        )


class SequenceDataset(Dataset):
    def __init__(self, indices, smiles, sequences, labels, drug_max_length=100, protein_max_length=1000):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.smiles = smiles
        self.sequences = sequences
        self.labels = labels
        self.drug_max_length = drug_max_length
        self.protein_max_length = protein_max_length

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        return (
            torch.from_numpy(encode_text(self.smiles[idx], DRUG_TOKEN, self.drug_max_length)),
            torch.from_numpy(
                encode_text(self.sequences[idx], PROTEIN_TOKEN, self.protein_max_length)
            ),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            idx,
        )


def make_ngram_vocabulary(values, ngram: int, max_size: int = 8192) -> dict[str, int]:
    counts = {}
    for value in np.asarray(values).astype(str):
        if len(value) < ngram:
            continue
        for start in range(len(value) - ngram + 1):
            token = value[start : start + ngram]
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:max_size]
    return {token: index + 1 for index, (token, _) in enumerate(ranked)}


def encode_ngrams(text: str, vocabulary: dict[str, int], ngram: int, max_length: int) -> np.ndarray:
    encoded = np.zeros(max_length, dtype=np.int64)
    text = str(text)
    limit = min(max_length, max(0, len(text) - ngram + 1))
    for position in range(limit):
        encoded[position] = vocabulary.get(text[position : position + ngram], 0)
    return encoded


class WideDTADataset(Dataset):
    def __init__(
        self,
        indices,
        smiles,
        sequences,
        labels,
        vocabularies,
        drug_max_length=100,
        protein_max_length=1000,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.smiles = smiles
        self.sequences = sequences
        self.labels = labels
        self.vocabularies = vocabularies
        self.drug_max_length = drug_max_length
        self.protein_max_length = protein_max_length

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        smiles = self.smiles[idx]
        sequence = self.sequences[idx]
        return (
            torch.from_numpy(encode_text(smiles, DRUG_TOKEN, self.drug_max_length)),
            torch.from_numpy(
                encode_ngrams(
                    smiles,
                    self.vocabularies["drug_ngram"],
                    2,
                    self.drug_max_length,
                )
            ),
            torch.from_numpy(encode_text(sequence, PROTEIN_TOKEN, self.protein_max_length)),
            torch.from_numpy(
                encode_ngrams(
                    sequence,
                    self.vocabularies["protein_ngram"],
                    3,
                    self.protein_max_length,
                )
            ),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            idx,
        )


ATOM_SYMBOLS = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As",
    "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti",
    "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg",
    "Pb", "Unknown",
]


def one_hot_unknown(value, choices):
    if value not in choices:
        value = choices[-1]
    return [value == choice for choice in choices]


def atom_features(atom) -> np.ndarray:
    values = (
        one_hot_unknown(atom.GetSymbol(), ATOM_SYMBOLS)
        + one_hot_unknown(atom.GetDegree(), list(range(11)))
        + one_hot_unknown(atom.GetTotalNumHs(), list(range(11)))
        + one_hot_unknown(atom.GetImplicitValence(), list(range(11)))
        + [atom.GetIsAromatic()]
    )
    result = np.asarray(values, dtype=np.float32)
    return result / max(float(result.sum()), 1.0)


@lru_cache(maxsize=8192)
def smiles_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")
    x = torch.tensor([atom_features(atom) for atom in molecule.GetAtoms()], dtype=torch.float32)
    edges = []
    for bond in molecule.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(begin, end), (end, begin)])
    if not edges:
        edges = [(0, 0)]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)


class GraphDataset(Dataset):
    def __init__(self, indices, smiles, sequences, labels, protein_max_length=1000):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.smiles = smiles
        self.sequences = sequences
        self.labels = labels
        self.protein_max_length = protein_max_length

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        graph = smiles_to_graph(str(self.smiles[idx])).clone()
        protein = torch.from_numpy(
            encode_text(self.sequences[idx], PROTEIN_TOKEN, self.protein_max_length)
        )
        return graph, protein, torch.tensor(self.labels[idx], dtype=torch.float32), idx


def graph_collate(items):
    graphs, proteins, labels, indices = zip(*items)
    return (
        Batch.from_data_list(list(graphs)),
        torch.stack(proteins),
        torch.stack(labels),
        torch.tensor(indices, dtype=torch.long),
    )


def one_hot(value, choices, unknown=False):
    if value not in choices:
        if not unknown:
            raise ValueError(f"{value!r} is not in the allowable set")
        value = choices[-1]
    return [value == choice for choice in choices]


def colddta_atom_features(atom) -> np.ndarray:
    values = (
        one_hot(atom.GetSymbol(), ATOM_SYMBOLS, unknown=True)
        + one_hot(atom.GetDegree(), list(range(11)))
        + one_hot(atom.GetTotalNumHs(), list(range(11)), unknown=True)
        + one_hot(atom.GetImplicitValence(), list(range(11)), unknown=True)
        + one_hot(
            atom.GetHybridization(),
            [
                Chem.rdchem.HybridizationType.SP,
                Chem.rdchem.HybridizationType.SP2,
                Chem.rdchem.HybridizationType.SP3,
                Chem.rdchem.HybridizationType.SP3D,
                Chem.rdchem.HybridizationType.SP3D2,
                "other",
            ],
            unknown=True,
        )
        + [atom.GetIsAromatic()]
    )
    try:
        values += one_hot(atom.GetProp("_CIPCode"), ["R", "S"], unknown=True)
    except KeyError:
        values += [False, False]
    values += [atom.HasProp("_ChiralityPossible")]
    result = np.asarray(values, dtype=np.float32)
    return result / max(float(result.sum()), 1.0)


@lru_cache(maxsize=8192)
def smiles_to_colddta_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")
    features = torch.tensor(
        np.stack([colddta_atom_features(atom) for atom in molecule.GetAtoms()]),
        dtype=torch.float32,
    )
    edges = []
    for bond in molecule.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(begin, end), (end, begin)])
    if not edges:
        edges = [(0, 0)]
    return Data(
        x=features,
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
    )


class ColdDTADataset(Dataset):
    def __init__(self, indices, smiles, sequences, labels, protein_max_length=1200):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.smiles = smiles
        self.sequences = sequences
        self.labels = labels
        self.protein_max_length = protein_max_length
        selected_smiles = np.unique(self.smiles[self.indices].astype(str))
        selected_sequences = np.unique(self.sequences[self.indices].astype(str))
        self.graphs = {
            value: smiles_to_colddta_graph(value) for value in selected_smiles
        }
        self.proteins = {
            value: torch.from_numpy(
                encode_text(
                    value,
                    COLDDTA_PROTEIN_TOKEN,
                    self.protein_max_length,
                )
            ).unsqueeze(0)
            for value in selected_sequences
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        graph = self.graphs[str(self.smiles[idx])].clone()
        graph.target = self.proteins[str(self.sequences[idx])].clone()
        return graph, torch.tensor(self.labels[idx], dtype=torch.float32), idx


def colddta_collate(items):
    graphs, labels, indices = zip(*items)
    return (
        Batch.from_data_list(list(graphs)),
        torch.stack(labels),
        torch.tensor(indices, dtype=torch.long),
    )


def mfr_aae_vocabulary(sequences):
    trigrams = set()
    for sequence in np.unique(np.asarray(sequences).astype(str)):
        reduced = "".join(MFR_AA_CLASS.get(char, "C") for char in sequence)
        padded = f"-{reduced}="
        trigrams.update(padded[index : index + 3] for index in range(len(padded) - 2))
    vocabulary = {token: index + 1 for index, token in enumerate(sorted(trigrams))}
    if len(vocabulary) >= 264:
        raise RuntimeError(f"MFR AAE vocabulary is too large: {len(vocabulary)}")
    return vocabulary


def encode_mfr_aae(sequence, vocabulary, max_length=1200):
    reduced = "".join(MFR_AA_CLASS.get(char, "C") for char in str(sequence))
    padded = f"-{reduced}="
    values = np.zeros(max_length, dtype=np.int64)
    for index in range(min(max_length, len(padded) - 2)):
        values[index] = vocabulary.get(padded[index : index + 3], 0)
    return values


class MFRDataset(Dataset):
    def __init__(
        self,
        indices,
        smiles,
        sequences,
        labels,
        raw_labels,
        aae_vocabulary,
        mfr_root,
        dataset,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.smiles = np.asarray(smiles).astype(str)
        self.sequences = np.asarray(sequences).astype(str)
        self.labels = labels
        self.raw_labels = np.asarray(raw_labels, dtype=np.float32)
        self.aae_vocabulary = aae_vocabulary

        mfr_root = Path(mfr_root)
        graph_module_path = mfr_root / "dataset" / "graph_features.py"
        import importlib.util

        spec = importlib.util.spec_from_file_location("official_mfr_graph_features", graph_module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.graphs = {}
        for value in np.unique(self.smiles[self.indices]):
            molecule = Chem.MolFromSmiles(value)
            if molecule is None:
                raise ValueError(f"Invalid SMILES: {value}")
            atoms = np.stack([module.atom_features(atom) for atom in molecule.GetAtoms()])
            adjacency = Chem.rdmolops.GetAdjacencyMatrix(molecule)
            fingerprint = AllChem.GetMorganFingerprintAsBitVect(molecule, 2, 2048)
            morgan = np.asarray(list(fingerprint.ToBitString()), dtype=np.float32)
            self.graphs[value] = (
                torch.tensor(atoms, dtype=torch.float32),
                torch.tensor(adjacency, dtype=torch.float32),
                torch.tensor(morgan, dtype=torch.float32),
            )

        keys = [
            line.strip()
            for line in (mfr_root / "dataset" / f"{dataset}_label_key.txt").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        binding = np.load(mfr_root / "dataset" / f"{dataset}_label.npy")
        self.binding_sites = {}
        for index, key in enumerate(keys):
            self.binding_sites.setdefault(
                key, torch.tensor(binding[index, :1200], dtype=torch.float32)
            )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        atoms, adjacency, morgan = self.graphs[self.smiles[idx]]
        sequence = self.sequences[idx]
        binding_mask = self.binding_sites.get(
            sequence[:10], torch.zeros(1200, dtype=torch.float32)
        )
        binding_target = binding_mask * float(self.raw_labels[idx])
        return (
            atoms,
            adjacency,
            morgan,
            torch.from_numpy(encode_text(sequence, PROTEIN_TOKEN, 1200)),
            torch.from_numpy(encode_mfr_aae(sequence, self.aae_vocabulary)),
            binding_target,
            torch.tensor(self.labels[idx], dtype=torch.float32),
            idx,
        )


def mfr_collate(items):
    atoms, adjacencies, morgans, words, aaes, sites, labels, indices = zip(*items)
    atom_count = max(value.shape[0] for value in atoms)
    batch_size = len(items)
    atom_batch = torch.zeros((batch_size, atom_count, 75), dtype=torch.float32)
    adjacency_batch = torch.zeros(
        (batch_size, atom_count, atom_count), dtype=torch.float32
    )
    for index, (atom, adjacency) in enumerate(zip(atoms, adjacencies)):
        count = atom.shape[0]
        atom_batch[index, :count] = atom
        adjacency_batch[index, :count, :count] = adjacency + torch.eye(count)
    return (
        atom_batch,
        torch.zeros((batch_size, 100), dtype=torch.long),
        adjacency_batch,
        torch.stack(morgans),
        torch.stack(words),
        torch.stack(aaes),
        torch.stack(sites),
        torch.stack(labels),
        torch.tensor(indices, dtype=torch.long),
    )


class CSDTAFeatureDataset(Dataset):
    def __init__(self, indices, drug_ids, protein_ids, labels, feature_dir):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.drug_ids = drug_ids
        self.protein_ids = protein_ids
        self.labels = labels
        feature_dir = Path(feature_dir)
        import json

        metadata = json.loads((feature_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata.get("status") not in {"ok", "smoke"}:
            raise RuntimeError(f"Incomplete CS-DTA feature cache: {feature_dir}")
        self.drug_index = metadata["drug_index"]
        self.protein_index = metadata["protein_index"]
        self.drug_features = np.load(feature_dir / "drug_features.npy", mmap_mode="r")
        self.drug_masks = np.load(feature_dir / "drug_masks.npy", mmap_mode="r")
        self.protein_features = np.load(feature_dir / "protein_features.npy", mmap_mode="r")
        self.protein_masks = np.load(feature_dir / "protein_masks.npy", mmap_mode="r")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        drug_position = self.drug_index[str(self.drug_ids[idx])]
        protein_position = self.protein_index[str(self.protein_ids[idx])]
        return (
            torch.from_numpy(np.array(self.drug_features[drug_position], copy=True)),
            torch.from_numpy(np.array(self.drug_masks[drug_position], copy=True)),
            torch.from_numpy(np.array(self.protein_features[protein_position], copy=True)),
            torch.from_numpy(np.array(self.protein_masks[protein_position], copy=True)),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            idx,
        )


def _pad_or_sample(tensor: torch.Tensor, count: int) -> torch.Tensor:
    if tensor.shape[0] == 0:
        return torch.zeros((count, tensor.shape[1]), dtype=tensor.dtype)
    generator = torch.Generator().manual_seed(42)
    if tensor.shape[0] >= count:
        return tensor[torch.randperm(tensor.shape[0], generator=generator)[:count]]
    repeats, remainder = divmod(count, tensor.shape[0])
    indices = torch.cat(
        [
            torch.arange(tensor.shape[0]).repeat(repeats),
            torch.randperm(tensor.shape[0], generator=generator)[:remainder],
        ]
    )
    return tensor[indices]


class PointCloudDataset(Dataset):
    def __init__(
        self,
        indices,
        drug_ids,
        protein_ids,
        point_cloud_dir,
        drug_embeddings,
        protein_embeddings,
        geometric_features,
        labels,
        total_points=1024,
        drug_points=64,
    ):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.drug_ids = drug_ids
        self.protein_ids = protein_ids
        self.point_cloud_dir = Path(point_cloud_dir)
        self.drug_embeddings = drug_embeddings
        self.protein_embeddings = protein_embeddings
        self.geometric_features = geometric_features
        self.labels = labels
        self.drug_points = drug_points
        self.protein_points = total_points - drug_points

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        idx = int(self.indices[position])
        path = self.point_cloud_dir / f"{str(self.drug_ids[idx]).strip()}_{str(self.protein_ids[idx]).strip()}.npz"
        with np.load(path) as values:
            drug_pos = torch.tensor(values["drug_pos"], dtype=torch.float32)
            drug_x = torch.tensor(values["drug_x"], dtype=torch.float32)
            protein_pos = torch.tensor(values["protein_pos"], dtype=torch.float32)
            protein_x = torch.tensor(values["protein_x"], dtype=torch.float32)
        drug_count = min(len(drug_pos), len(drug_x))
        protein_count = min(len(protein_pos), len(protein_x))
        drug = _pad_or_sample(torch.cat([drug_pos[:drug_count], drug_x[:drug_count]], dim=-1), self.drug_points)
        protein = _pad_or_sample(
            torch.cat([protein_pos[:protein_count], protein_x[:protein_count]], dim=-1),
            self.protein_points,
        )
        return (
            drug,
            protein,
            torch.from_numpy(self.drug_embeddings[idx]),
            torch.from_numpy(self.protein_embeddings[idx]),
            torch.from_numpy(self.geometric_features[idx]),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            idx,
        )
