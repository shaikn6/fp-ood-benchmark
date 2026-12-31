# Colab A100 run, 2026-12-30 — captured results

Recovered from the live notebook output. The session's Drive mount was never granted, so
`/content/fpood_results` was lost when the runtime disconnected; these per-split means are the
surviving record. Three seeds (42, 43, 44) per split, 30 epochs, bf16, A100-SXM4-40GB,
activation checkpointing off (full memory), bundle verified against the committed runs at
commit 8059d27.

## Hardware-comparability anchor — ESM-2 650M, chromophore head, color_ood

| metric | value |
|---|---|
| mean R2 | -0.252 (floor -0.871) |
| MAE | 17.84 (naive 26.15) |
| Spearman rho | +0.143 |

The committed chromophore run gives -0.168 on this split, so this environment sits ~0.08 below
it. Earlier measurement put the per-seed gap at mean |dR2| = 0.108, above the 0.05 pairing
threshold: these rows are comparable in distribution but must NOT be pooled per seed with the
committed tables.

## ESM-2 150M, generic head, full LoRA schedule

| split | mean R2 | floor | MAE | naive MAE | rho |
|---|---|---|---|---|---|
| random | +0.397 | -0.001 | 15.55 | 23.30 | +0.606 |
| color_ood | -0.380 | -0.871 | 19.23 | 26.15 | +0.151 |
| family_cluster | -0.078 | -0.051 | 25.56 | 25.53 | +0.135 |
| identity_lt50 | -0.247 | -0.008 | 42.92 | 34.78 | -0.277 |
| identity_lt30 | -14.193 | -7.814 | 34.09 | 26.57 | -0.054 |

The model fits in distribution (random R2 +0.397, rho +0.606) and then fails on every shifted
split, ending below the naive floor on both identity splits and ranking negatively on
identity_lt50. The collapse therefore does not come from capacity: it reproduces at 150M what
was documented at 650M.

## ESM-2 650M, FluorCode LoRA placement (rank 16, alpha 32, last 6 of 33 layers)

Run at this paper's 30-epoch, dropout-0.05 budget — FluorCode's rank and placement, not their
schedule. The assertion confirmed layers [27, 28, 29, 30, 31, 32] with four attention adapters
each.

| split | mean R2 | floor | MAE | naive MAE | rho |
|---|---|---|---|---|---|
| random | +0.455 | -0.001 | 14.91 | 23.30 | +0.646 |
| color_ood | -0.301 | -0.871 | 18.60 | 26.15 | +0.130 |
| family_cluster | -0.069 | -0.051 | 26.20 | 25.53 | +0.065 |
| identity_lt50 | -0.117 | -0.008 | 39.95 | 34.78 | -0.180 |
| identity_lt30 | -8.975 | -7.814 | 26.59 | 26.57 | -0.220 |

Against the committed 650M full-schedule row (identity_lt30 -14.807, color_ood -0.132,
identity_lt50 -0.151, family_cluster -0.285, random +0.467), their configuration does not close
the OOD gap. The apparent identity_lt30 gain is not a gain in ranking: MAE lands at 26.59
against a naive 26.57, exactly the training-mean baseline, while rho falls to -0.220. The
predictions merely stop overshooting. The shift is also confounded by the ~0.08 environment
offset above and sits within this split's seed spread, which ran from -10.7 to -18.7.

## Not run

ProtT5 embeddings were computed but lost with the runtime. The wrong-position control and the
3B seeds 45/46 never started.
