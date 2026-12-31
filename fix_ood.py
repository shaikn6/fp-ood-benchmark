"""Can anything actually beat the naive floor out of distribution?

The fine-tunes collapse OOD: on the identity splits they end up WORSE than predicting the
training mean. This script asks, on frozen 650M embeddings and the same fixed splits,
whether a different predictor recovers usable signal -- and in particular whether
distance-aware shrinkage removes the "worse than naive" failure mode.

Every hyperparameter is chosen without touching test labels.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV

df = pd.read_csv("data/fp_dataset.csv")
valid = np.where(df.brightness.notna().values)[0]      # the 593 labelled subset, bundle order
E = np.load("data/emb/esm2_650M.npy")[valid]
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)   # cosine geometry
b = json.load(open("data/ft_bundle.json"))
y = np.array(b["brightness"], float)
assert len(y) == E.shape[0], (len(y), E.shape)


def metrics(yt, yp, ytr_mean):
    ss = ((yt - yp) ** 2).sum()
    r2 = 1 - ss / ((yt - yt.mean()) ** 2).sum()
    naive_r2 = 1 - ((yt - ytr_mean) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()
    rho = spearmanr(yt, yp).statistic if len(set(np.round(yp, 9))) > 1 else 0.0
    return r2, np.abs(yt - yp).mean(), (rho if np.isfinite(rho) else 0.0), naive_r2


def permutation_p(yte, nn_idx, ytr, observed, n=2000, seed=0):
    """How often does retrieval do this well when the training labels are shuffled?

    The neighbour choice is held fixed and only the labels attached to it are permuted,
    so this isolates "the retrieved neighbour carries brightness information" from
    "the test set happens to sit where any prediction looks good".
    """
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        ysh = ytr.copy()
        rng.shuffle(ysh)
        hits += np.abs(yte - ysh[nn_idx]).mean() <= observed
    return hits / n


def knn(Etr, ytr, Ete, k):
    S = Ete @ Etr.T
    idx = np.argsort(-S, axis=1)[:, :k]
    w = np.take_along_axis(S, idx, 1)
    w = np.clip(w, 1e-6, None)
    return (ytr[idx] * w).sum(1) / w.sum(1)


def shrink_weights(Etr, Ete):
    """w in [0,1] from how close a test point sits to the training set.

    Calibrated only on the training set's own leave-one-out similarity spread, so no
    test label and no test-set statistic is used to pick the scale.
    """
    Str = Etr @ Etr.T
    np.fill_diagonal(Str, -np.inf)
    s_tr = Str.max(1)                                   # leave-one-out nearest-neighbour sim
    lo, hi = np.quantile(s_tr, 0.05), np.quantile(s_tr, 0.95)
    s_te = (Ete @ Etr.T).max(1)
    return np.clip((s_te - lo) / (hi - lo + 1e-9), 0, 1)


rows = []
for sp, d in b["splits"].items():
    tr, te = np.array(d["train"]), np.array(d["test"])
    Etr, Ete, ytr, yte = E[tr], E[te], y[tr], y[te]
    m = ytr.mean()

    # The paper's floor is the training MEAN. On these skewed splits the training MEDIAN is a
    # much harder baseline, so both are reported: a method that only beats the mean has beaten
    # a straw man.
    preds = {"naive": np.full(len(te), m), "naive_median": np.full(len(te), np.median(ytr))}
    preds["ridge"] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Etr, ytr).predict(Ete)
    rf = RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=-1).fit(Etr, ytr)
    preds["rf"] = rf.predict(Ete)
    for k in (1, 5, 10, 25):
        preds[f"knn{k}"] = knn(Etr, ytr, Ete, k)

    w = shrink_weights(Etr, Ete)
    for base in ("ridge", "rf"):
        preds[f"{base}+shrink"] = w * preds[base] + (1 - w) * m

    nn_idx = (Ete @ Etr.T).argmax(1)                    # the kNN1 neighbour, for the null
    for name, yp in preds.items():
        r2, mae, rho, nr2 = metrics(yte, yp, m)
        rows.append(dict(split=sp, method=name, r2=r2, mae=mae, rho=rho,
                         naive_r2=nr2, naive_mae=np.abs(yte - m).mean(),
                         naive_median_mae=np.abs(yte - np.median(ytr)).mean(),
                         mean_w=w.mean(),
                         perm_p=(permutation_p(yte, nn_idx, ytr, mae)
                                 if name == "knn1" else np.nan)))

out = pd.DataFrame(rows)
for sp in out.split.unique():
    s = out[out.split == sp]
    nm, nmed = s.naive_mae.iloc[0], s.naive_median_mae.iloc[0]
    print(f"\n=== {sp}   (naive R2 floor {s.naive_r2.iloc[0]:+.3f}, naive-mean MAE {nm:.2f}, "
          f"naive-median MAE {nmed:.2f}, mean shrink w {s.mean_w.iloc[0]:.2f}) ===")
    for _, r in s.iterrows():
        # Only a method that beats the HARDER of the two floors has actually beaten a baseline.
        beat = ("  <-- beats both floors" if r.mae < min(nm, nmed) - 1e-9
                and not r.method.startswith("naive") else "")
        p = f"  p={r.perm_p:.3f}" if np.isfinite(r.perm_p) else ""
        print(f"   {r.method:14s} R2={r.r2:+8.3f}  MAE={r.mae:6.2f}  rho={r.rho:+.3f}{p}{beat}")
out.to_csv("data/fix_ood_frozen650M.csv", index=False)
print("\nwrote data/fix_ood_frozen650M.csv")
