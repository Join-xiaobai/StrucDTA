# Split Manifest Summary

Status: fixed split-index JSON files were generated on 2026-06-03 and are distributed in this directory.

## Generated Split Counts

| Dataset | Split | Rows | Train count | Test count | Held-out ID type | Held-out ID count |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Davis | warm | 30,056 | 24,044 | 6,012 | none | 0 |
| Davis | drug-cold | 30,056 | 24,310 | 5,746 | drug_id | 13 |
| Davis | target-cold | 30,056 | 24,072 | 5,984 | protein_id | 88 |
| KIBA | warm | 118,254 | 94,603 | 23,651 | none | 0 |
| KIBA | drug-cold | 118,254 | 95,809 | 22,445 | drug_id | 422 |
| KIBA | target-cold | 118,254 | 97,850 | 20,404 | protein_id | 45 |

## Synced JSON Files

```text
davis_warm_split_indices.json
davis_drug_cold_split_indices.json
davis_target_cold_split_indices.json
kiba_warm_split_indices.json
kiba_drug_cold_split_indices.json
kiba_target_cold_split_indices.json
split_manifest_summary.json
```

The JSON files contain explicit outer-training and outer-test row indices and should be used with feature tables that preserve the released row order.
