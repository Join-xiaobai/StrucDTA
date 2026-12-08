# StrucDTA: Evaluating Standalone 3D Point-Cloud Representations with $E(3)$-Invariant Dual Encoders for Drug–Target Affinity Prediction

This repository hosts both the **redesigned StrucDTA V2 / Gated (`StrucDTAVariable` & `StrucDTAGated`)** codebase, Stage I–II E0–E8 audit/evaluation scripts, and per-protein 3D structure quality CSV manifests (`Supplementary_Data/`), alongside the preserved **Legacy V1** reference implementation and matched baselines.

## What's New in StrucDTA V2 / Gated

- **Separate $E(3)$-Invariant Dual Encoders (`models/strucdta_variable.py`, `models/strucdta_variable_gated.py`):** Dedicated drug atom ($F_d=10$) and protein $\mathrm{C}_\alpha$ ($F_p=21$) point-cloud encoders with masked centroid centering, intra-entity masked $k$-NN, distance-only 16-center Gaussian RBF edge features (no raw XYZ or non-invariant displacement vectors), and pre-pooling masked structural token compatibility attention. `StrucDTAGated` adds entity-specific distance scales ($8\,\text{\AA}$ drug / $15\,\text{\AA}$ protein), 4D local $E(3)$ invariants, and zero-initialized residual edge gates $\tanh(\gamma_m^{(l)})$ (verified to $\max|\Delta\hat{y}| = 1.91\times 10^{-6}$ under $SO(3)$ rotations and $\pm 100\,\text{\AA}$ translations).
- **Variable-Length Point Clouds with FPS & Padding Masks (`data/variable_pointcloud_dataset.py`):** Eliminates legacy repeated-point padding (38.57M duplicated protein rows across Davis and KIBA) using true variable-length arrays, zero-padding with boolean masks propagated everywhere, and deterministic farthest point sampling (FPS).
- **E0–E8 Audit, Outer-Split, and External Benchmark Utilities (`protocol/`):**
  - `run_e0_audit.py`, `audit_structure_matchers.py`, `audit_point_clouds.py`, `build_strict_structure_map.py`
  - `build_variable_point_clouds.py`, `build_outer_splits.py`, `build_bindingdb_external.py`
  - `train_variable_model.py`, `train_variable_gated_fast.py`, `run_e6_e7_e8_e3_all.py`
- **Verified Supplementary Data Manifests (`Supplementary_Data/`):**
  - Per-protein 3D structure source & quality CSVs across 891 PDBs (`davis_protein_structure_quality.csv`, `kiba_protein_structure_quality.csv`, `chembl_protein_structure_quality.csv`)
  - Reconstructed 337-compound EGFR overlap table (`egfr_337_matched_compounds.csv`)
  - Full-convergence E1/E2 summary (`e1_e2_full_runs_summary.csv`), Davis 7/7 `StrucDTAGated` results (`davis_e1_gated_7variants.csv`), E6 noise & pLDDT stratification (`e6_coordinate_noise_robustness.csv`, `e6_plddt_quality_stratification.csv`), E7-A BindingDB drug-novel ErbB external evaluation (`e7_bindingdb_erbb_enrichment.csv`), and E8 outer-split 95% CIs (`e8_e2_outer_ci95.csv`).

### V2 Directory Additions

```text
StrucDTA/
|-- models/
|   |-- strucdta_variable.py            # V2 separate E(3)-invariant dual encoders
|   `-- strucdta_variable_gated.py      # Multi-scale gated E(3)-invariant refinement
|-- data/
|   |-- variable_pointcloud_dataset.py  # Variable-length masked point-cloud dataset + FPS
|   `-- split_indices/                  # Legacy V1 fixed outer split manifests
|-- protocol/
|   |-- run_e0_audit.py                 # E0 provenance & hygiene orchestrator
|   |-- audit_structure_matchers.py     # Legacy vs. strict structure matcher audit
|   |-- audit_point_clouds.py           # Point duplication audit
|   |-- build_strict_structure_map.py   # Deterministic 0-fallback protein matcher
|   |-- build_variable_point_clouds.py  # Clean variable-length point-cloud builder
|   |-- build_outer_splits.py           # 5 independent outer splits generator
|   |-- build_bindingdb_external.py     # BindingDB human-kinase deduplicated builder
|   |-- train_variable_model.py         # V2 full-convergence E1/E2 trainer
|   |-- train_variable_gated_fast.py    # Fast RAM-cached StrucDTAGated trainer (O(N log N) CI)
|   `-- run_e6_e7_e8_e3_all.py          # E6 invariance/noise/pLDDT, E7 ErbB, E8 cluster bootstrap
|-- Supplementary_Data/                 # 10 verified audit & evaluation CSV manifests
|-- config_e0_e3.json                   # Stage I configuration template
`-- smoke_test.py                       # Quick V2 forward-pass & invariance sanity check
```

---

## Legacy V1 Reference Snapshot

The original Legacy V1 core code and matched baseline implementations are preserved below for full traceability with the isolated Legacy V1 reference tables in the manuscript:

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
