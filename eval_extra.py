# Extra evals: leave-one-family-out CV and top-K retrieval. Reuses cached files only.
import json, warnings, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")
df = pd.read_csv("data/fp_dataset.csv"); AA = "ACDEFGHIKLMNPQRSTVWY"
def comp(s):
    s = "".join(c for c in s.upper() if c in AA); n = max(len(s), 1)
    return [s.count(a)/n for a in AA] + [float(len(s))]
valid = np.where(df.brightness.notna().values)[0]; g2s = {g: s for s, g in enumerate(valid)}
bdf = df.iloc[valid].reset_index(drop=True); y = bdf.brightness.to_numpy(float)
E = np.load("data/emb/esm2_150M.npy"); assert E.shape[0] == len(df)
REPS = {"composition": np.array([comp(s) for s in bdf.seq]), "esm2_150M": E[valid]}
ID = np.load("data/identity_matrix.npy"); assert ID.shape == (len(y), len(y)) == (593, 593)
print("shapes", {k: v.shape for k, v in REPS.items()}, ID.shape)
rf = lambda: RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)

# ---- Task 1: families ----
D = 1 - ID; D = (D + D.T)/2; np.fill_diagonal(D, 0); D = np.clip(D, 0, None)
MIN = 15; best = None
for method in ("average", "complete"):
    Z = linkage(squareform(D, checks=False), method=method)
    for t in np.arange(0.30, 0.99, 0.01):
        g = fcluster(Z, t=t, criterion="distance"); sz = np.bincount(g)[1:]
        u = int((sz >= MIN).sum()); cov = sz[sz >= MIN].sum()/len(y)
        if 4 <= u <= 8 and (best is None or cov > best[0] + 1e-9): best = (cov, method, float(t), g)
cov, method, thr, g = best
sz = np.bincount(g); fam = {c: np.where(g == c)[0] for c in range(1, g.max()+1) if sz[c] >= MIN}
other = np.setdiff1d(np.arange(len(y)), np.concatenate(list(fam.values())))
print(f"linkage={method} threshold={thr:.2f} usable_families={len(fam)} sizes={[len(v) for v in fam.values()]} other={len(other)} coverage={cov:.3f}")
t1 = {"linkage": method, "distance_threshold": thr, "family_sizes": [int(len(v)) for v in fam.values()], "other_size": int(len(other)), "folds": []}
for c, te in fam.items():
    tr = np.setdiff1d(np.arange(len(y)), te); assert len(set(tr) & set(te)) == 0
    row = {"family": int(c), "n_test": int(len(te)), "n_train": int(len(tr)), "overlap": 0,
           "max_test_train_identity": float(ID[np.ix_(te, tr)].max()), "test_brightness_mean": float(y[te].mean())}
    p = np.full(len(te), y[tr].mean()); row["Naive"] = {"r2": float(r2_score(y[te], p)), "mae": float(mean_absolute_error(y[te], p))}
    for rep, X in REPS.items():
        m = rf().fit(X[tr], y[tr]); p = m.predict(X[te])
        row[f"{rep}-RF"] = {"r2": float(r2_score(y[te], p)), "mae": float(mean_absolute_error(y[te], p))}
    t1["folds"].append(row); print(row)
models = ["Naive", "composition-RF", "esm2_150M-RF"]
t1["macro"] = {m: {k: float(np.mean([f[m][k] for f in t1["folds"]])) for k in ("r2", "mae")} for m in models}
print("macro", t1["macro"])

# ---- Task 2: top-10 retrieval ----
def load_idx(fn): return np.array([g2s[x] for x in np.loadtxt(fn, dtype=int).ravel()])
splits = {"color_ood": (np.where(bdf.em_max.values <= 565)[0], np.where(bdf.em_max.values > 565)[0]),
          "identity_lt30": (load_idx("data/splits/id30_train.txt"), load_idx("data/splits/id30_test.txt"))}
t2 = {}; K = 10
for s, (tr, te) in splits.items():
    assert len(set(tr) & set(te)) == 0
    true_top = set(te[np.argsort(-y[te])[:K]]); r = {"n_train": int(len(tr)), "n_test": int(len(te)), "overlap": 0,
        "test_mean": float(y[te].mean()), "oracle_top10_mean": float(np.sort(y[te])[-K:].mean()), "random_p_at_10": K/len(te)}
    for rep, X in REPS.items():
        m = rf().fit(X[tr], y[tr]); p = m.predict(X[te]); top = te[np.argsort(-p)[:K]]
        r[f"{rep}-RF"] = {"p_at_10": len(true_top & set(top))/K, "top10_mean_true": float(y[top].mean()), "r2": float(r2_score(y[te], p))}
    t2[s] = r; print(s, r)
json.dump({"task1_leave_one_family_out": t1, "task2_top10_retrieval": t2}, open("data/eval_extra.json", "w"), indent=1)
json.load(open("data/eval_extra.json")); print("json valid")
