# RESULTS (brightness unless noted). Cells are r2 / MAE.

## Leakage and split checks

| split | n_train | n_test | index overlap | max test-train identity | mean of per-test max identity |
|---|---|---|---|---|---|
| family_cluster | 413 | 180 | 0 | 0.391 | 0.283 |
| color_ood | 375 | 218 | 0 | 0.996 | 0.730 |
| identity_lt50 | 486 | 107 | 0 | 0.470 | 0.086 |
| identity_lt30 | 537 | 56 | 0 | 0.233 | 0.052 |

family_cluster: 14 clusters (largest 323, singletons 4); test uses 3, train uses 11; clusters shared between train and test: 0.

## Brightness, rep = composition

| split | n_train/n_test | Ridge | RandomForest | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| color_ood | 375/218 | -1.597 / 28.2 | -1.266 / 26.3 | -0.375 / 19.6 | -1.347 / 24.7 | -2.033 / 29.0 | -0.871 / 26.1 |
| identity_lt50 | 486/107 | -0.264 / 40.8 | -0.548 / 48.3 | 0.118 / 33.2 | -0.067 / 37.4 | -1.112 / 57.9 | -0.008 / 34.8 |
| identity_lt30 | 537/56 | -17.282 / 30.1 | -27.494 / 47.7 | -6.494 / 21.1 | -18.854 / 36.1 | -32.895 / 49.3 | -7.814 / 26.6 |
| family_cluster | 413/180 | -0.033 / 26.2 | -0.148 / 28.7 | -0.085 / 30.0 | -0.130 / 25.9 | 0.008 / 25.6 | -0.051 / 25.5 |
| random (5 seeds, mean±std) | 475/118 | 0.215±0.044 / 21.1±1.2 | 0.466±0.060 / 16.1±0.5 | 0.461±0.108 / 15.8±1.2 | 0.468±0.040 / 16.1±0.8 | 0.271±0.144 / 20.1±2.3 | -0.005±0.007 / 24.8±0.8 |

## Brightness, rep = esm2_150M

| split | n_train/n_test | Ridge | RandomForest | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| color_ood | 375/218 | -8.855 / 47.7 | -0.963 / 26.0 | -0.515 / 20.7 | -1.221 / 26.9 | -0.302 / 18.4 | -0.871 / 26.1 |
| identity_lt50 | 486/107 | -15.865 / 143.7 | -0.341 / 46.9 | 0.133 / 33.3 | -0.156 / 42.5 | -0.710 / 53.4 | -0.008 / 34.8 |
| identity_lt30 | 537/56 | -541.442 / 171.7 | -35.115 / 52.9 | -4.865 / 21.5 | -30.908 / 47.0 | -5.607 / 16.5 | -7.814 / 26.6 |
| family_cluster | 413/180 | -0.554 / 32.3 | 0.055 / 25.2 | -0.047 / 25.5 | -0.006 / 25.9 | -0.044 / 27.2 | -0.051 / 25.5 |
| random (5 seeds, mean±std) | 475/118 | -0.224±0.737 / 20.5±1.4 | 0.434±0.084 / 17.1±1.2 | 0.418±0.074 / 16.8±0.8 | 0.429±0.103 / 16.6±1.2 | 0.377±0.086 / 18.3±2.1 | -0.005±0.007 / 24.8±0.8 |

## Brightness, rep = esm2_650M

| split | n_train/n_test | Ridge | RandomForest | KNN | HGB | MLP | Naive |
|---|---|---|---|---|---|---|---|
| color_ood | 375/218 | -21.429 / 71.2 | -0.881 / 25.2 | -0.861 / 23.0 | -0.722 / 22.8 | -0.629 / 21.5 | -0.871 / 26.1 |
| identity_lt50 | 486/107 | -74.728 / 300.0 | -0.528 / 50.2 | -0.006 / 36.0 | -0.389 / 47.2 | -0.275 / 42.3 | -0.008 / 34.8 |
| identity_lt30 | 537/56 | -2842.888 / 465.0 | -57.256 / 68.2 | -14.160 / 29.0 | -62.175 / 70.6 | -8.745 / 24.1 | -7.814 / 26.6 |
| family_cluster | 413/180 | -1.696 / 48.3 | 0.037 / 26.5 | -0.048 / 28.3 | 0.074 / 23.6 | 0.014 / 24.4 | -0.051 / 25.5 |
| random (5 seeds, mean±std) | 475/118 | -0.043±0.100 / 22.4±1.2 | 0.403±0.038 / 17.9±0.9 | 0.418±0.054 / 17.3±0.8 | 0.466±0.075 / 16.4±1.5 | 0.400±0.106 / 17.6±1.7 | -0.005±0.007 / 24.8±0.8 |

## Bootstrap 95% CI on MAE (1000 resamples of the test set, seed 0)

| split | rep | model | MAE | 95% CI |
|---|---|---|---|---|
| random | composition | RandomForest | 15.5 | [12.5, 19.2] |
| random | esm2_650M | RandomForest | 17.8 | [14.8, 21.4] |
| random | esm2_650M | Ridge | 22.1 | [17.3, 27.0] |
| random | composition | Naive | 24.3 | [20.9, 28.8] |
| color_ood | composition | RandomForest | 26.3 | [23.9, 28.5] |
| color_ood | esm2_650M | RandomForest | 25.2 | [23.3, 27.1] |
| color_ood | esm2_650M | Ridge | 71.2 | [61.6, 80.7] |
| color_ood | composition | Naive | 26.1 | [24.6, 27.8] |
| identity_lt50 | composition | RandomForest | 48.3 | [43.4, 53.4] |
| identity_lt50 | esm2_650M | RandomForest | 50.2 | [45.6, 55.0] |
| identity_lt50 | esm2_650M | Ridge | 300.0 | [251.7, 348.5] |
| identity_lt50 | composition | Naive | 34.8 | [29.1, 40.3] |
| identity_lt30 | composition | RandomForest | 47.7 | [44.1, 50.9] |
| identity_lt30 | esm2_650M | RandomForest | 68.2 | [63.6, 72.8] |
| identity_lt30 | esm2_650M | Ridge | 465.0 | [420.9, 504.6] |
| identity_lt30 | composition | Naive | 26.6 | [24.6, 28.3] |
| family_cluster | composition | RandomForest | 28.7 | [24.7, 32.5] |
| family_cluster | esm2_650M | RandomForest | 26.5 | [23.2, 30.2] |
| family_cluster | esm2_650M | Ridge | 48.3 | [43.2, 53.5] |
| family_cluster | composition | Naive | 25.5 | [21.8, 29.5] |

## Multi-property (random seed 42 vs color_ood), r2 / MAE

| property | rep | model | random | color_ood |
|---|---|---|---|---|
| em_max | composition | Ridge | 0.558 / 32.1 (n=667/166) | -7.789 / 123 (n=576/257) |
| em_max | composition | RandomForest | 0.725 / 20 (n=667/166) | -7.181 / 120 (n=576/257) |
| em_max | composition | Naive | -0.001 / 52.4 (n=667/166) | -6.801 / 120 (n=576/257) |
| em_max | esm2_150M | Ridge | 0.751 / 21.9 (n=667/166) | -6.870 / 110 (n=576/257) |
| em_max | esm2_150M | RandomForest | 0.753 / 21.5 (n=667/166) | -6.984 / 119 (n=576/257) |
| em_max | esm2_150M | Naive | -0.001 / 52.4 (n=667/166) | -6.801 / 120 (n=576/257) |
| qy | composition | Ridge | 0.096 / 0.189 (n=549/137) | -1.548 / 0.291 (n=460/226) |
| qy | composition | RandomForest | 0.388 / 0.143 (n=549/137) | -1.536 / 0.312 (n=460/226) |
| qy | composition | Naive | -0.011 / 0.214 (n=549/137) | -1.774 / 0.327 (n=460/226) |
| qy | esm2_150M | Ridge | -0.611 / 0.214 (n=549/137) | -5.431 / 0.419 (n=460/226) |
| qy | esm2_150M | RandomForest | 0.344 / 0.159 (n=549/137) | -1.543 / 0.311 (n=460/226) |
| qy | esm2_150M | Naive | -0.011 / 0.214 (n=549/137) | -1.774 / 0.327 (n=460/226) |
| ext_coeff | composition | Ridge | 0.216 / 2.56e+04 (n=482/120) | -1.124 / 3.76e+04 (n=382/220) |
| ext_coeff | composition | RandomForest | 0.315 / 2.2e+04 (n=482/120) | -0.442 / 3.22e+04 (n=382/220) |
| ext_coeff | composition | Naive | -0.022 / 2.9e+04 (n=482/120) | -0.057 / 2.81e+04 (n=382/220) |
| ext_coeff | esm2_150M | Ridge | -0.405 / 2.91e+04 (n=482/120) | -3.689 / 6.1e+04 (n=382/220) |
| ext_coeff | esm2_150M | RandomForest | 0.428 / 2.13e+04 (n=482/120) | -0.090 / 2.85e+04 (n=382/220) |
| ext_coeff | esm2_150M | Naive | -0.022 / 2.9e+04 (n=482/120) | -0.057 / 2.81e+04 (n=382/220) |
| brightness | composition | Ridge | 0.224 / 20.6 (n=475/118) | -1.597 / 28.2 (n=375/218) |
| brightness | composition | RandomForest | 0.480 / 15.5 (n=475/118) | -1.266 / 26.3 (n=375/218) |
| brightness | composition | Naive | -0.000 / 24.3 (n=475/118) | -0.871 / 26.1 (n=375/218) |
| brightness | esm2_150M | Ridge | -1.469 / 21.7 (n=475/118) | -8.855 / 47.7 (n=375/218) |
| brightness | esm2_150M | RandomForest | 0.476 / 15.7 (n=475/118) | -0.963 / 26 (n=375/218) |
| brightness | esm2_150M | Naive | -0.000 / 24.3 (n=475/118) | -0.871 / 26.1 (n=375/218) |

## OOD detection (identity_lt30, RF-composition abs error vs standardized-composition distance to nearest train)

Spearman rho = 0.460, p = 0.000366, n = 56
