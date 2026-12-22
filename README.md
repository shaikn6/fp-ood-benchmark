# FP-OOD: a cross-family generalization benchmark for fluorescent-protein property prediction

Machine-learning models for fluorescent proteins (FPs) are usually scored on random train/test splits, but FPs cluster into a few evolutionary lineages, so a random split puts near-identical variants on both sides. FP-OOD measures the question that matters in practice: can a model trained on known FPs predict a *new* color or a *new* family? It contains 833 FPbase proteins, five evaluation splits (random, color extrapolation, test-to-train identity below 50%, identity below 30%, family cluster), six model families, three representations (amino-acid composition, ESM-2 150M and ESM-2 650M embeddings) and a naive mean-predictor baseline as an honesty floor. Full write-up: [`PAPER.md`](PAPER.md) / [`PAPER.pdf`](PAPER.pdf).

## Headline result

Brightness, RandomForest on amino-acid composition (R² / MAE) against the Naive mean baseline. Source: [`RESULTS_TABLES.md`](RESULTS_TABLES.md). The random split is the mean over 5 seeds.

| Split | RandomForest R² / MAE | Naive R² / MAE |
|---|---|---|
| random | 0.466 / 16.1 | -0.005 / 24.8 |
| color_ood | -1.266 / 26.3 | -0.871 / 26.1 |
| identity < 50% | -0.548 / 48.3 | -0.008 / 34.8 |
| identity < 30% | -27.494 / 47.7 | -7.814 / 26.6 |
| family_cluster | -0.148 / 28.7 | -0.051 / 25.5 |

![MAE by split](figures/fig1_mae_by_split.png)

**Key finding:** models beat the mean baseline on random splits but collapse to, or below, it under every distribution shift; frozen ESM-2 150M/650M embeddings do not rescue generalization.

## Repository layout

| Path | Contents |
|---|---|
| `PAPER.md`, `PAPER.pdf`, `LITERATURE.md` | Paper draft and literature notes |
| `RESULTS_TABLES.md`, `RESULTS.md` | Result tables (all splits, representations, models, bootstrap CIs) |
| `figures/` | Figures used in the paper |
| `data/fp_dataset.csv` | Curated 833-protein dataset (from FPbase) |
| `data/identity_matrix.npy` | Pairwise sequence-identity matrix |
| `data/splits/*.txt` | Train/test index lists for the splits |
| `data/emb/` | ESM-2 150M and 650M embeddings (`.npy`) |
| `data/results_full.json`, `results.json`, `results_v2.json` | Raw experiment outputs |
| `fetch_fpbase.py` | Downloads the raw FPbase data |
| `features.py` | Feature construction |
| `splits.py`, `splits_v2.py` | Split generation |
| `baseline.py`, `baseline_v2.py` | Baseline models |
| `ood_detect.py` | Distance-to-training vs. error analysis |
| `experiments_full.py` | Full experiment suite |
| `embed_full.py`, `esm2_colab.py` | ESM-2 embedding pipeline (local / Colab) |
| `nwid.c` | C implementation of the sequence-identity aligner |

## Reproduce

```bash
pip install -r requirements.txt
python experiments_full.py
```

The compiled aligner library (`libnwid.dylib`) is not tracked; build it from `nwid.c` if needed. Embeddings in `data/emb/` can be regenerated with `embed_full.py`.

## Related artifacts

- Kaggle dataset: https://www.kaggle.com/datasets/shaikizaaz/fpbase-fluorescent-protein-properties
- Kaggle notebook: https://www.kaggle.com/code/shaikizaaz/fp-prediction-why-random-splits-lie-ood-demo

## License and citation

MIT, see [`LICENSE`](LICENSE). Citation metadata is in [`CITATION.cff`](CITATION.cff).
