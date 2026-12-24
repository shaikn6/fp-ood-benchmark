"""Local robustness checks on frozen 650M embeddings (no GPU), both reusing the
main suite's RandomForest config and family clustering so numbers line up with
Table 3 / experiments_full.py:
(A) family-split sensitivity: GroupKFold over single-linkage clusters at identity
    cutoffs 0.30..0.60, to show the collapse is not an artifact of one threshold
    (and that a clean whole-cluster holdout is degenerate because one lineage
    dominates FPbase).
(B) learning curve: R2/MAE versus training fraction on the main family_cluster
    split, to show whether more data of the same kind would close the gap.
Writes data/improve_local.json.
"""
import json, csv
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

rows = list(csv.DictReader(open("data/fp_dataset.csv")))
bidx = [i for i, r in enumerate(rows) if r.get("brightness", "").strip() not in ("", "NA", "nan")]
y = np.array([float(rows[i]["brightness"]) for i in bidx])
E = np.load("data/emb/esm2_650M.npy")[bidx]            # (593,1280) frozen 650M, brightness subset
S = np.load("data/identity_matrix.npy")                # (593,593) aligned to bidx order
n = len(y)


def rf(tr, te, seed=42):
    """Frozen-650M RandomForest, same config as experiments_full.py (default trees)."""
    m = RandomForestRegressor(random_state=seed).fit(E[tr], y[tr])
    p = m.predict(E[te]); c = np.full(len(te), y[tr].mean())
    return p, c


def single_linkage_labels(thr):
    """Cluster label per protein; single-linkage edge when identity >= thr."""
    parent = list(range(n))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    ii, jj = np.where(np.triu(S >= thr, 1))
    for a, b in zip(ii, jj): parent[find(a)] = find(b)
    lab = {}
    return np.array([lab.setdefault(find(i), len(lab)) for i in range(n)])


out = {"family_sensitivity": {}, "learning_curve": {}}
print("=== (A) family-split sensitivity, frozen 650M RF, GroupKFold over single-linkage clusters ===")
print(f"{'thresh':>7} {'nclust':>6} {'folds':>6} {'maxfold':>8} {'R2':>9} {'floorR2':>9} {'MAE_vs_naive':>15}")
for t in [0.3, 0.4, 0.5, 0.6]:
    g = single_linkage_labels(t); nc = len(set(g)); k = min(5, nc)
    oof = np.full(n, np.nan); naive = np.full(n, np.nan); fold_sizes = []
    for tr, te in GroupKFold(n_splits=k).split(E, y, g):
        p, c = rf(tr, te); oof[te] = p; naive[te] = c[0]; fold_sizes.append(int(len(te)))
    r2 = float(r2_score(y, oof)); fr2 = float(r2_score(y, naive))
    mae = float(mean_absolute_error(y, oof)); fmae = float(mean_absolute_error(y, naive))
    rec = {"n_clusters": int(nc), "n_folds": int(k), "max_fold_test": max(fold_sizes),
           "pooled_r2": round(r2, 3), "floor_r2": round(fr2, 3),
           "pooled_mae": round(mae, 2), "naive_mae": round(fmae, 2),
           # one lineage cluster holds ~half the data; when it is a whole test fold there is no real holdout
           "degenerate": bool(max(fold_sizes) > 0.4 * n)}
    out["family_sensitivity"][f"id{int(t*100)}"] = rec
    print(f"{t:>7.2f} {nc:>6} {k:>6} {max(fold_sizes):>8} {r2:>+9.3f} {fr2:>+9.3f} {mae:>7.2f}/{fmae:.2f}"
          f"{'  DEGENERATE' if rec['degenerate'] else ''}")

# (B) exact main-suite family_cluster split: single linkage at identity >= 0.40, 80/20 group split, seed 42
D = 1 - S; D = (D + D.T) / 2; np.fill_diagonal(D, 0)
groups = fcluster(linkage(squareform(D, checks=False), method="single"), t=0.60, criterion="distance")
ftr, fte = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(np.zeros(n), y, groups))
floor = np.full(len(fte), y[ftr].mean())  # fixed naive mean-predictor floor (full-train mean)
fr2 = round(float(r2_score(y[fte], floor)), 3); fmae = round(float(mean_absolute_error(y[fte], floor)), 2)
print(f"\n=== (B) learning curve on the main family_cluster split (n_test={len(fte)}, floor R2={fr2} MAE={fmae}) ===")
print(f"{'frac':>5} {'ntrain':>6} {'R2 (mean +/- sd over 10 draws)':>34} {'MAE':>8}")
for frac in [0.25, 0.5, 0.75, 1.0]:
    k = int(len(ftr) * frac)
    r2s, maes = [], []
    for sd in range(10):  # 10 draws vary both the subsample and the forest seed (seed only at frac 1.0)
        sub = ftr if frac == 1.0 else np.random.RandomState(sd).choice(ftr, k, replace=False)
        p, _ = rf(sub, fte, seed=sd)
        r2s.append(r2_score(y[fte], p)); maes.append(mean_absolute_error(y[fte], p))
    out["learning_curve"][f"{frac:.2f}"] = {"n_train": int(k),
        "r2_mean": round(float(np.mean(r2s)), 3), "r2_sd": round(float(np.std(r2s)), 3),
        "mae_mean": round(float(np.mean(maes)), 2), "floor_r2": fr2, "naive_mae": fmae}
    print(f"{frac:>5.2f} {k:>6} {np.mean(r2s):>+11.3f}+/-{np.std(r2s):.2f} {np.mean(maes):>8.2f}")

json.dump(out, open("data/improve_local.json", "w"), indent=2)
print("\nwrote data/improve_local.json")
