# Full OOD benchmark suite: brightness x splits x reps x models, family_cluster, bootstrap CI, multi-property, OOD detection.
import json, warnings, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform, cdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")

df = pd.read_csv("data/fp_dataset.csv")
AA = "ACDEFGHIKLMNPQRSTVWY"
def comp(s):
    s = "".join(c for c in s.upper() if c in AA); n = max(len(s), 1)
    return [s.count(a)/n for a in AA] + [float(len(s))]
REPS_ALL = {"composition": np.array([comp(s) for s in df.seq]),
            "esm2_150M": np.load("data/emb/esm2_150M.npy"),
            "esm2_650M": np.load("data/emb/esm2_650M.npy")}
assert all(v.shape[0] == len(df) for v in REPS_ALL.values())
print({k: v.shape for k, v in REPS_ALL.items()})

def make_models():
    return {"Ridge": make_pipeline(StandardScaler(), Ridge()),
            "RandomForest": RandomForestRegressor(random_state=42),
            "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
            "HGB": HistGradientBoostingRegressor(random_state=42),
            "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128,64), max_iter=500, early_stopping=True, random_state=42)),
            "Naive": DummyRegressor(strategy="mean")}

def color(em): return np.where(em < 485, "blue", np.where(em <= 565, "green", "red"))
def evaluate(X, y, tr, te, models=None):
    out, preds = {}, {}
    for n, m in (models or make_models()).items():
        m.fit(X[tr], y[tr]); p = m.predict(X[te]); preds[n] = p
        out[n] = {"r2": float(r2_score(y[te], p)), "mae": float(mean_absolute_error(y[te], p)),
                  "n_train": int(len(tr)), "n_test": int(len(te))}
    return out, preds
def rand_split(n, seed):
    perm = np.random.RandomState(seed).permutation(n); nt = int(0.2*n); return perm[nt:], perm[:nt]

# ---------------- brightness (593 subset) ----------------
valid = np.where(df.brightness.notna().values)[0]            # global idx of subset rows, subset order
bdf = df.iloc[valid].reset_index(drop=True); y = bdf.brightness.to_numpy(float)
g2s = {g: s for s, g in enumerate(valid)}
ID = np.load("data/identity_matrix.npy"); assert ID.shape == (593, 593)
REPS = {k: v[valid] for k, v in REPS_ALL.items()}
def load_idx(fn): return np.array([g2s[g] for g in np.loadtxt(fn, dtype=int).ravel()])

splits, checks = {}, {}
splits["color_ood"] = (np.where(bdf.em_max.values <= 565)[0], np.where(bdf.em_max.values > 565)[0])
for thr, t in [(50, 0.5), (30, 0.3)]:
    splits[f"identity_lt{thr}"] = (load_idx(f"data/splits/id{thr}_train.txt"), load_idx(f"data/splits/id{thr}_test.txt"))
# family clusters: single linkage, link when identity >= 0.40 (distance <= 0.60)
D = 1 - ID; D = (D + D.T)/2; np.fill_diagonal(D, 0)
Z = linkage(squareform(D, checks=False), method="single")
groups = fcluster(Z, t=0.60, criterion="distance")
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
ftr, fte = next(gss.split(np.zeros(len(y)), y, groups))
splits["family_cluster"] = (ftr, fte)
sizes = np.bincount(groups)[1:]
checks["family_cluster"] = {"n_clusters": int(groups.max()), "largest_cluster": int(sizes.max()), "n_singletons": int((sizes==1).sum()),
    "test_clusters": int(len(set(groups[fte]))), "train_clusters": int(len(set(groups[ftr]))),
    "shared_clusters_train_test": int(len(set(groups[fte]) & set(groups[ftr])))}
for name, (tr, te) in splits.items():
    c = checks.setdefault(name, {})
    c["n_train"], c["n_test"] = int(len(tr)), int(len(te))
    c["index_overlap"] = int(len(set(tr) & set(te)))
    c["max_test_train_identity"] = float(ID[np.ix_(te, tr)].max())
    c["mean_max_test_train_identity"] = float(ID[np.ix_(te, tr)].max(1).mean())
for thr in (50, 30):
    n = f"identity_lt{thr}"; checks[n]["threshold"] = thr/100; checks[n]["pass_max_identity_le_threshold"] = bool(checks[n]["max_test_train_identity"] <= thr/100 + 1e-9)
print(json.dumps(checks, indent=1))
for n in ("identity_lt50", "identity_lt30"):
    assert checks[n]["index_overlap"] == 0

records, preds_store = [], {}
def add(prop, split, rep, res, seed=None):
    for m, v in res.items(): records.append({"property": prop, "split": split, "seed": seed, "rep": rep, "model": m, **v})
for rep, X in REPS.items():
    for seed in (42, 0, 1, 2, 3):
        tr, te = rand_split(len(y), seed); res, p = evaluate(X, y, tr, te); add("brightness", "random", rep, res, seed)
        if seed == 42: preds_store[("random", rep)] = (te, p)
    for sp, (tr, te) in splits.items():
        res, p = evaluate(X, y, tr, te); add("brightness", sp, rep, res); preds_store[(sp, rep)] = (te, p)
    print("done", rep, flush=True)

# random-split mean/std
rdf = pd.DataFrame([r for r in records if r["split"] == "random"])
rand_summary = {f"{rep}|{m}": {"r2_mean": float(g.r2.mean()), "r2_std": float(g.r2.std(ddof=1)), "mae_mean": float(g.mae.mean()), "mae_std": float(g.mae.std(ddof=1)), "n_seeds": int(len(g))}
                for (rep, m), g in rdf.groupby(["rep", "model"])}

# ---------------- bootstrap CI on MAE ----------------
rng = np.random.RandomState(0); boot = {}
for sp in ["random"] + list(splits):
    for rep, m in [("composition", "RandomForest"), ("esm2_650M", "RandomForest"), ("esm2_650M", "Ridge"), ("composition", "Naive")]:
        te, p = preds_store[(sp, rep)]; yt = y[te]; err = np.abs(yt - p[m]); n = len(te)
        bs = np.array([err[rng.randint(0, n, n)].mean() for _ in range(1000)])
        boot[f"{sp}|{rep}|{m}"] = {"mae": float(err.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_test": int(n)}

# ---------------- multi-property ----------------
multi = []
for prop in ["em_max", "qy", "ext_coeff"]:
    idx = np.where(df[prop].notna().values)[0]; yp = df[prop].to_numpy(float)[idx]; emp = df.em_max.to_numpy(float)[idx]
    sp_p = {"random": rand_split(len(idx), 42), "color_ood": (np.where(emp <= 565)[0], np.where(emp > 565)[0])}
    for rep in ("composition", "esm2_150M"):
        X = REPS_ALL[rep][idx]
        for sp, (tr, te) in sp_p.items():
            models = {k: v for k, v in make_models().items() if k in ("Ridge", "RandomForest", "Naive")}
            res, _ = evaluate(X, yp, tr, te, models)
            for m, v in res.items(): multi.append({"property": prop, "split": sp, "rep": rep, "model": m, **v})
    print("done", prop, len(idx), flush=True)
for r in records:
    if r["split"] in ("random", "color_ood") and r["seed"] in (None, 42):
        if r["rep"] in ("composition", "esm2_150M") and r["model"] in ("Ridge", "RandomForest", "Naive"):
            multi.append({"property": "brightness", **{k: r[k] for k in ("split", "rep", "model", "r2", "mae", "n_train", "n_test")}})

# ---------------- OOD detection on identity_lt30 ----------------
tr, te = splits["identity_lt30"]; Xc = REPS["composition"]
sc = StandardScaler().fit(Xc[tr]); dmin = cdist(sc.transform(Xc[te]), sc.transform(Xc[tr])).min(1)
_, p = evaluate(Xc, y, tr, te, {"RandomForest": RandomForestRegressor(random_state=42)}); ae = np.abs(y[te] - p["RandomForest"])
rho, pv = spearmanr(dmin, ae); ood = {"rho": float(rho), "p": float(pv), "n": int(len(te))}

out = {"checks": checks, "records": records, "random_summary": rand_summary, "bootstrap_mae_ci": boot, "multi_property": multi, "ood_detection_lt30": ood}
json.dump(out, open("data/results_full.json", "w"), indent=1)

# ---------------- markdown ----------------
R = pd.DataFrame(records); L = []
L.append("# RESULTS (brightness unless noted). Cells are r2 / MAE.\n")
L.append("## Leakage and split checks\n\n| split | n_train | n_test | index overlap | max test-train identity | mean of per-test max identity |\n|---|---|---|---|---|---|")
for k, c in checks.items(): L.append(f"| {k} | {c['n_train']} | {c['n_test']} | {c['index_overlap']} | {c['max_test_train_identity']:.3f} | {c['mean_max_test_train_identity']:.3f} |")
fc = checks["family_cluster"]; L.append(f"\nfamily_cluster: {fc['n_clusters']} clusters (largest {fc['largest_cluster']}, singletons {fc['n_singletons']}); test uses {fc['test_clusters']}, train uses {fc['train_clusters']}; clusters shared between train and test: {fc['shared_clusters_train_test']}.\n")
models = ["Ridge", "RandomForest", "KNN", "HGB", "MLP", "Naive"]
for rep in REPS:
    L.append(f"## Brightness, rep = {rep}\n\n| split | n_train/n_test | " + " | ".join(models) + " |\n|---|---|" + "---|"*len(models))
    s = R[(R.rep == rep) & (R.split != "random")]
    for sp in splits:
        row = s[s.split == sp]; cell = lambda m: "%.3f / %.1f" % tuple(row[row.model == m][["r2", "mae"]].iloc[0])
        L.append(f"| {sp} | {row.n_train.iloc[0]}/{row.n_test.iloc[0]} | " + " | ".join(cell(m) for m in models) + " |")
    rr = rand_summary; cells = " | ".join("%.3f±%.3f / %.1f±%.1f" % (rr[f"{rep}|{m}"]["r2_mean"], rr[f"{rep}|{m}"]["r2_std"], rr[f"{rep}|{m}"]["mae_mean"], rr[f"{rep}|{m}"]["mae_std"]) for m in models)
    L.append(f"| random (5 seeds, mean±std) | {R[(R.rep==rep)&(R.split=='random')].n_train.iloc[0]}/{R[(R.rep==rep)&(R.split=='random')].n_test.iloc[0]} | {cells} |\n")
L.append("## Bootstrap 95% CI on MAE (1000 resamples of the test set, seed 0)\n\n| split | rep | model | MAE | 95% CI |\n|---|---|---|---|---|")
for k, v in boot.items():
    sp, rep, m = k.split("|"); L.append(f"| {sp} | {rep} | {m} | {v['mae']:.1f} | [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}] |")
L.append("\n## Multi-property (random seed 42 vs color_ood), r2 / MAE\n\n| property | rep | model | random | color_ood |\n|---|---|---|---|---|")
M = pd.DataFrame(multi)
for (p_, rep, m), g in M.groupby(["property", "rep", "model"], sort=False):
    f = lambda sp: "%.3f / %.3g (n=%d/%d)" % (lambda r: (r.r2, r.mae, r.n_train, r.n_test))(g[g.split == sp].iloc[0])
    L.append(f"| {p_} | {rep} | {m} | {f('random')} | {f('color_ood')} |")
L.append(f"\n## OOD detection (identity_lt30, RF-composition abs error vs standardized-composition distance to nearest train)\n\nSpearman rho = {ood['rho']:.3f}, p = {ood['pval'] if 'pval' in ood else ood['p']:.3g}, n = {ood['n']}\n")
open("RESULTS_TABLES.md", "w").write("\n".join(L))
print("ALL DONE")
