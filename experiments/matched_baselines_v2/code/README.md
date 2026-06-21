# Matched baseline suite

This directory contains the common-protocol implementations used to compare
representation families under the same outer splits, inner folds,
training-only preprocessing, checkpoint selection, and metric code.

## Included models

- `embedding_fusion`: pooled ChemBERTa/ESM2 embedding control
- `deepdta`: sequence CNN
- `graphdta_gin`: molecular GIN plus protein sequence encoder
- `widedta`: multi-channel sequence CNN adapter
- `hif_dta`: hierarchical feature-fusion adapter
- `vidta`: virtual-node graph-attention adapter
- `moltrans`: lightweight interaction-attention adapter
- `strucdta`: the repository's point-cloud model

The `*-style` adapters retain the defining representation mechanism of their
model family while using this repository's shared evaluation protocol. They
are not byte-for-byte copies of external official repositories.

## Protocol

1. Load the released outer train/test membership from `data/split_indices/`.
2. Build five inner folds from the outer-training partition.
3. Use `GroupKFold` by drug for drug-cold and by protein for target-cold.
4. Fit imputation and scaling on the inner-training rows only.
5. Select the checkpoint using inner-validation CI.
6. Evaluate the fixed outer test partition once for each fold.

## Example

From the repository root:

```bash
python experiments/matched_baselines_v2/code/run_matched.py \
  --dataset davis \
  --split target_cold \
  --model deepdta \
  --fold 1 \
  --epochs 300 \
  --patience 50 \
  --device cuda \
  --output-dir outputs/baselines/davis/target_cold/deepdta/fold1
```

Use `--smoke` for a one-epoch wiring check. Run folds 1 through 5 to obtain a
complete matched comparison.
