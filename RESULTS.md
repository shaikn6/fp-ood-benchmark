# Results

| target | model | split | R² | MAE | n_train | n_test |
|---|---|---|---|---|---|---|
| em_max | Ridge | random | 0.603 | 30.874 | 666 | 167 |
| em_max | RandomForest | random | 0.638 | 18.973 | 666 | 167 |
| em_max | Ridge | color_ood | -7.789 | 123.486 | 576 | 257 |
| em_max | RandomForest | color_ood | -7.211 | 119.869 | 576 | 257 |
| brightness | Ridge | random | 0.098 | 18.818 | 477 | 116 |
| brightness | RandomForest | random | 0.388 | 15.270 | 477 | 116 |
| brightness | Ridge | color_ood | -1.597 | 28.238 | 375 | 218 |
| brightness | RandomForest | color_ood | -1.235 | 25.969 | 375 | 218 |


## v2: family/identity splits

Identity = identical columns of semi-global alignment / shorter length (own C aligner, `nwid.c`; MMseqs2/CD-HIT not installed). Test clusters held out whole; verified max test-train identity: 0.470 (<50%), 0.233 (<30%). **Family/lineage split skipped**: `fpbase_raw.json` has no parent/lineage/ancestor field. Naive = train-mean `DummyRegressor`.

| target | split | model | R² | MAE | n_train | n_test |
|---|---|---|---|---|---|---|
| brightness | random | Ridge | 0.098 | 18.818 | 477 | 116 |
| brightness | random | RandomForest | 0.388 | 15.270 | 477 | 116 |
| brightness | random | Naive(mean) | -0.001 | 21.195 | 477 | 116 |
| brightness | color_ood | Ridge | -1.597 | 28.238 | 375 | 218 |
| brightness | color_ood | RandomForest | -1.235 | 25.969 | 375 | 218 |
| brightness | color_ood | Naive(mean) | -0.871 | 26.147 | 375 | 218 |
| brightness | identity_lt50 | Ridge | -0.264 | 40.798 | 486 | 107 |
| brightness | identity_lt50 | RandomForest | -0.530 | 48.530 | 486 | 107 |
| brightness | identity_lt50 | Naive(mean) | -0.008 | 34.780 | 486 | 107 |
| brightness | identity_lt30 | Ridge | -17.282 | 30.087 | 537 | 56 |
| brightness | identity_lt30 | RandomForest | -28.395 | 48.601 | 537 | 56 |
| brightness | identity_lt30 | Naive(mean) | -7.814 | 26.567 | 537 | 56 |
| em_max | random | Ridge | 0.603 | 30.874 | 666 | 167 |
| em_max | random | RandomForest | 0.638 | 18.973 | 666 | 167 |
| em_max | random | Naive(mean) | -0.011 | 52.799 | 666 | 167 |
| em_max | color_ood | Ridge | -7.789 | 123.486 | 576 | 257 |
| em_max | color_ood | RandomForest | -7.211 | 119.869 | 576 | 257 |
| em_max | color_ood | Naive(mean) | -6.801 | 119.617 | 576 | 257 |
| em_max | identity_lt50 | Ridge | -1.635 | 115.094 | 486 | 107 |
| em_max | identity_lt50 | RandomForest | -0.246 | 83.024 | 486 | 107 |
| em_max | identity_lt50 | Naive(mean) | -0.208 | 79.876 | 486 | 107 |
| em_max | identity_lt30 | Ridge | -0.845 | 117.088 | 537 | 56 |
| em_max | identity_lt30 | RandomForest | -0.829 | 114.688 | 537 | 56 |
| em_max | identity_lt30 | Naive(mean) | -1.042 | 122.822 | 537 | 56 |

OOD detection (identity_lt30, RF abs error vs nearest-train Euclidean distance, n_test=56): Spearman ρ = 0.457 (p=0.0004) on standardized 21-dim features; ρ = -0.462 (p=0.0003) on raw features, where the unscaled length column (~240 vs ~0.05 for compositions) dominates the distance.
