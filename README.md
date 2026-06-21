# StrucDTA: 3D point-cloud drug-target affinity modeling

This repository contains the core implementation of **StrucDTA**, a multimodal
drug-target affinity (DTA) model that combines drug and protein point clouds,
pretrained molecular/protein embeddings, engineered descriptors, cross-attention,
and a regression-plus-ranking objective.

The repository is a curated code snapshot from the active research server. It
contains the model, data loader, preprocessing code, common training pipeline,
matched baseline implementations, and fixed Davis/KIBA split manifests. Raw
datasets, processed point clouds, pretrained model files, checkpoints, logs, and
experiment outputs are intentionally excluded.

## Contents

```text
point_cloud_model/
|-- StrucDTA.py                         # StrucDTA network definition
|-- dta_dataset.py                      # point-cloud/embedding dataset loader
|-- train_dta.py                        # cross-validation training loop
|-- regression_metrics.py               # MSE, MAE, RMSE, R2, correlations, CI
|-- common_utils.py                     # logging and reproducibility helpers
|-- main.py                             # convenience preprocessing/training entry
|-- requirements.txt
|-- data/
|   `-- split_indices/                  # fixed outer split manifests
|-- data_preprocessing/
|   |-- point_cloud_coordinate_construction.py
|   `-- matchers/                       # Davis, KIBA, and ChEMBL ID matchers
`-- experiments/
    `-- matched_baselines_v2/code/      # common-protocol comparison models
```

Formal ablation launchers, interpretability rendering, case-study code, docking,
molecular dynamics, checkpoints, and result files are not included in this
core-code release.

## Model overview

For each drug-target interaction, the model consumes three information streams:

1. **Point-cloud stream**
   - Drug points: Cartesian coordinates plus 10 atom-type channels.
   - Protein points: Cartesian coordinates plus 21 residue-type channels.
   - A residual EdgeConv encoder builds local point representations.
   - Drug-, protein-, and joint-query attention summarizes encoded points.
2. **Pretrained embedding stream**
   - Drug embedding columns use the `emb_drug_*` prefix.
   - Protein embedding columns use the `emb_target_*` prefix.
   - Projected drug and protein vectors are combined with an elementwise product.
3. **Descriptor stream**
   - Remaining numeric feature columns are standardized using training statistics.
   - A compact MLP encodes these descriptors before multimodal fusion.

The fused representation feeds two output heads. The regression head predicts
affinity, while the ranking head supplies a hard-pair focal RankNet objective
during training.

## Environment

Python 3.10 or later and a CUDA-enabled PyTorch installation are recommended.
Install the PyTorch build appropriate for the local CUDA driver first, then run:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.
`torch-geometric` may require wheels matching the installed PyTorch and CUDA
versions; consult its installation matrix if a standard pip installation cannot
resolve compatible binaries.

## Data layout

Place raw benchmark files under the following layout before preprocessing:

```text
data/dta/
|-- davis/
|   |-- ligands.txt
|   |-- proteins.txt
|   |-- Y
|   `-- prot_3d_for_Davis/
|       `-- *.pdb
`-- kiba/
    |-- ligands.txt
    |-- proteins.txt
    |-- Y
    `-- prot_3d_for_KIBA/
        `-- *.pdb
```

The preprocessing code expects local pretrained model directories at:

```text
data_preprocessing/models/chemberta/
data_preprocessing/models/esm2_t33_650M_UR50D/
```

The generated dataset layout is:

```text
data_preprocessing/<dataset>/
|-- dta_features.csv
|-- drug_embeddings.pkl
|-- target_embeddings.pkl
`-- point_cloud/
    `-- <drug_id>_<protein_id>.npz
```

### Feature table contract

`dta_features.csv` must preserve one row per interaction and contain at least:

| Column or prefix | Meaning |
|---|---|
| `drug_id` | drug identifier |
| `protein_id` | target identifier |
| `smiles` | canonical or source SMILES |
| `sequence` | protein amino-acid sequence |
| `affinity` | regression label |
| `emb_drug_*` | pretrained drug embedding dimensions |
| `emb_target_*` | pretrained protein embedding dimensions |
| other numeric columns | engineered descriptor inputs |

Each interaction archive is named `<drug_id>_<protein_id>.npz` and contains:

| Key | Description |
|---|---|
| `drug_pos` | drug Cartesian coordinates |
| `drug_x` | drug atom feature matrix |
| `protein_pos` | protein Cartesian coordinates |
| `protein_x` | protein residue feature matrix |
| `y` | affinity value stored with the interaction |

### Structure-mapping validation

The matcher modules are included as a snapshot of the server preprocessing code.
Before regenerating a formal dataset, verify every dataset target identifier
against its intended structure file and produce an explicit mapping manifest.
For strict use, unmatched identifiers should be rejected or manually resolved;
automatic coverage fallbacks should not be treated as verified mappings.

## Preprocessing

Set `TARGET_DATASET` near the bottom of
`data_preprocessing/point_cloud_coordinate_construction.py` to `davis` or `kiba`,
then run:

```bash
python data_preprocessing/point_cloud_coordinate_construction.py
```

The pipeline reads the benchmark matrices, obtains pretrained embeddings,
constructs descriptor columns, generates interaction point-cloud archives, and
writes `dta_features.csv`.

Before a large preprocessing run, verify:

- every protein ID has the intended PDB mapping;
- all embedding dimensions are consistent;
- generated NPZ files contain the five expected keys;
- coordinates and feature arrays have matching first dimensions;
- failed conformers or missing structures are logged and handled explicitly;
- no train/test information is used when fitting downstream scalers.

## Training StrucDTA

### Convenience entry point

Edit the configuration block at the top of `main.py`:

```python
DATASET_NAME = "kiba"

CONFIG = {
    "dataset_name": DATASET_NAME,
    "label_col": "affinity",
    "id_cols": ["drug_id", "protein_id"],
    "training_args": {
        "split_types": ["target_cold"],
        "num_folds": 5,
        "num_epochs": 300,
        "batch_size": 64,
        "lr": 1e-4,
        "weight_decay": 1e-5,
        "patience": 50,
        "seed": 42,
    },
}
```

Then run:

```bash
python main.py
```

If processed files are absent, `main.py` invokes preprocessing. Outputs are
written under `result/dta_experiment/<dataset>/` and are ignored by Git.

### Fixed-manifest matched runner

For experiments that must use the released outer split manifests and an inner
validation fold, use the common matched runner:

```bash
python experiments/matched_baselines_v2/code/run_matched.py \
  --dataset kiba \
  --split target_cold \
  --model strucdta \
  --fold 1 \
  --epochs 300 \
  --patience 50 \
  --batch-size 64 \
  --device cuda \
  --output-dir outputs/strucdta/kiba/target_cold/fold1
```

Repeat with `--fold 1` through `--fold 5`. Available split names are `warm`,
`drug_cold`, and `target_cold`.

## Matched baselines

The shared runner includes seven comparison models:

| CLI name | Representation family |
|---|---|
| `embedding_fusion` | pooled pretrained drug/protein embeddings |
| `deepdta` | drug and protein sequence CNNs |
| `graphdta_gin` | molecular GIN plus protein sequence encoder |
| `widedta` | multi-channel sequence CNN adapter |
| `hif_dta` | hierarchical feature-fusion adapter |
| `vidta` | virtual-node graph-attention adapter |
| `moltrans` | lightweight interaction-attention adapter |

Example:

```bash
python experiments/matched_baselines_v2/code/run_matched.py \
  --dataset davis \
  --split drug_cold \
  --model graphdta_gin \
  --fold 1 \
  --epochs 300 \
  --patience 50 \
  --device cuda \
  --output-dir outputs/baselines/davis/drug_cold/graphdta_gin/fold1
```

Use `--smoke` to check data loading and one-epoch execution before launching a
full run. The WideDTA-, HiF-DTA-, ViDTA-, and MolTrans-style implementations are
matched representation-family adapters, not exact copies of external official
repositories.

## Fixed split manifests

`data/split_indices/` contains outer train/test row indices for Davis and KIBA:

| Dataset | Split | Total rows | Train | Test | Held-out entities |
|---|---|---:|---:|---:|---:|
| Davis | warm | 30,056 | 24,044 | 6,012 | 0 |
| Davis | drug-cold | 30,056 | 24,310 | 5,746 | 13 drugs |
| Davis | target-cold | 30,056 | 24,072 | 5,984 | 88 proteins |
| KIBA | warm | 118,254 | 94,603 | 23,651 | 0 |
| KIBA | drug-cold | 118,254 | 95,809 | 22,445 | 422 drugs |
| KIBA | target-cold | 118,254 | 97,850 | 20,404 | 45 proteins |

These files are row-index manifests. The feature table must preserve the same row
order used when the manifests were generated. Reordering or filtering the CSV
invalidates the indices unless new manifests are generated.

## Metrics and outputs

The training code reports:

- mean squared error (MSE)
- mean absolute error (MAE)
- root mean squared error (RMSE)
- coefficient of determination (R2)
- Pearson correlation
- Spearman correlation
- concordance index (CI)

The matched runner stores fold-level configuration, selected epoch, validation
metrics, test metrics, and checkpoints under the supplied `--output-dir`.
Checkpoint and output directories are excluded by `.gitignore`.

## Reproducibility checklist

Before reporting a new result:

1. Record the commit hash and dependency environment.
2. Verify feature-table row count and split-manifest compatibility.
3. Validate drug/protein structure mappings and NPZ keys.
4. Fit missing-value handling and scalers on training rows only.
5. Select checkpoints on inner-validation data, not the outer test set.
6. Run all five folds with the same outer partition and seed convention.
7. Report fold-level values together with mean and sample standard deviation.

## Repository scope

This repository intentionally does not redistribute Davis/KIBA source data,
processed point-cloud arrays, pretrained ChemBERTa/ESM2 files, trained weights,
or third-party model repositories. Users are responsible for obtaining source
datasets and pretrained models under their respective licenses.

For questions or corrections, use the GitHub issue tracker with the command,
dataset, split, fold, commit hash, and relevant error trace.
