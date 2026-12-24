# Controls 1, 3, 4 (control 2 = ft_controls.py). Splits built exactly as finetune_esm2.py / experiments_full.py.
import json, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr, hypergeom
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
warnings.filterwarnings("ignore")
df = pd.read_csv("data/fp_dataset.csv"); valid = np.where(df.brightness.notna().values)[0]; g2s = {g: s for s, g in enumerate(valid)}
bdf = df.iloc[valid].reset_index(drop=True); assert len(bdf) == 593
y = bdf.brightness.to_numpy(float); em = bdf.em_max.to_numpy(float)
def load_idx(fn): return np.array([g2s[g] for g in np.loadtxt(fn, dtype=int).ravel()])
perm = np.random.RandomState(42).permutation(593); nt = int(0.2 * 593)
SPL = {"random": (perm[nt:], perm[:nt]), "color_ood": (np.where(em <= 565)[0], np.where(em > 565)[0]),
       "identity_lt50": (load_idx("data/splits/id50_train.txt"), load_idx("data/splits/id50_test.txt")),
       "identity_lt30": (load_idx("data/splits/id30_train.txt"), load_idx("data/splits/id30_test.txt"))}
checks = {}
for k, (tr, te) in SPL.items():
    ov = len(set(tr) & set(te)); checks[k] = {"n_train": int(len(tr)), "n_test": int(len(te)), "overlap": ov}; print(k, checks[k]); assert ov == 0
E35 = np.load("data/emb/esm2_35M.npy")[valid]; E150 = np.load("data/emb/esm2_150M.npy")[valid]; assert E35.shape == (593, 480)
def make_models():
    return {"Ridge": make_pipeline(StandardScaler(), Ridge()), "RandomForest": RandomForestRegressor(random_state=42),
            "KNN": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)), "HGB": HistGradientBoostingRegressor(random_state=42),
            "MLP": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128,64), max_iter=500, early_stopping=True, random_state=42)),
            "Naive": DummyRegressor(strategy="mean")}
# ---- Control 1
c1 = {}
for sp, (tr, te) in SPL.items():
    assert len(set(tr) & set(te)) == 0; c1[sp] = {}
    for n, m in make_models().items():
        p = m.fit(E35[tr], y[tr]).predict(E35[te]); c1[sp][n] = {"r2": float(r2_score(y[te], p)), "mae": float(mean_absolute_error(y[te], p))}
# ---- Control 3
R = json.load(open("data/results_full.json"))["records"]
# sanity: recompute of 150M on color_ood must match stored record
chk = make_models()["RandomForest"].fit(E150[SPL["color_ood"][0]], y[SPL["color_ood"][0]]).predict(E150[SPL["color_ood"][1]])
stored = [r for r in R if r["split"] == "color_ood" and r["rep"] == "esm2_150M" and r["model"] == "RandomForest"][0]["mae"]
print("repro check RF150 color_ood MAE", mean_absolute_error(y[SPL["color_ood"][1]], chk), "stored", stored)
c3 = {}
for sp in ("color_ood", "identity_lt50", "identity_lt30"):
    cands = [(r["mae"], r["r2"], r["rep"], r["model"]) for r in R if r["split"] == sp and r["seed"] is None and r["model"] != "Naive"]
    cands += [(v["mae"], v["r2"], "esm2_35M", n) for n, v in c1[sp].items() if n != "Naive"]
    naive = [r["mae"] for r in R if r["split"] == sp and r["model"] == "Naive" and r["rep"] == "composition"][0]
    cands.sort(); b = cands[0]
    c3[sp] = {"naive_mae": naive, "best_frozen": {"mae": b[0], "r2": b[1], "rep": b[2], "model": b[3]},
              "top3": [{"mae": c[0], "r2": c[1], "rep": c[2], "model": c[3]} for c in cands[:3]],
              "n_heads_beating_naive_mae": int(sum(c[0] < naive for c in cands)), "n_heads": len(cands),
              "n_heads_r2_positive": int(sum(c[1] > 0 for c in cands)),
              "rf_mae": {rep: [c[0] for c in cands if c[2] == rep and c[3] == "RandomForest"][0] for rep in ("composition", "esm2_150M", "esm2_650M", "esm2_35M")}}
# ---- Control 4
c4 = {}
for sp in ("color_ood", "identity_lt30"):
    tr, te = SPL[sp]; n = len(te); yt = y[te]; c4[sp] = {"n_test": int(n), "test_mean": float(yt.mean())}
    for head in ("KNN", "RF"):
        per = {K: {"p": [], "enr": []} for K in (5, 10, 20)}; rho = []
        for seed in range(10):
            m = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)) if head == "KNN" else RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=4)
            p = m.fit(E150[tr], y[tr]).predict(E150[te]); rho.append(spearmanr(p, yt)[0])
            order_p = np.argsort(-p, kind="stable")
            for K in per:
                tt = set(np.argsort(-yt)[:K]); top = order_p[:K]; per[K]["p"].append(len(tt & set(top)) / K); per[K]["enr"].append(float(yt[top].mean() - yt.mean()))
        r = {"spearman_mean": float(np.mean(rho)), "spearman_sd": float(np.std(rho, ddof=1)), "spearman_min": float(np.min(rho)), "spearman_max": float(np.max(rho))}
        for K, d in per.items():
            hits = round(np.mean(d["p"]) * K)
            r[f"K{K}"] = {"p_mean": float(np.mean(d["p"])), "p_sd": float(np.std(d["p"], ddof=1)), "random_p": K / n,
                          "hypergeom_p_at_mean_hits": float(hypergeom.sf(hits - 1, n, K, K)) if hits > 0 else 1.0,
                          "top_minus_testmean_brightness_mean": float(np.mean(d["enr"])), "top_minus_testmean_sd": float(np.std(d["enr"], ddof=1))}
        c4[sp][head] = r; print(sp, head, json.dumps(r)[:400])
json.dump({"checks": checks, "control1_frozen_35M": c1, "control3_best_frozen_vs_naive": c3, "control4_topk": c4}, open("data/_controls_123.json", "w"), indent=1)
print("saved")
