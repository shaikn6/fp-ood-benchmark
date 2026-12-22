import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from features import featurize_all
df = pd.read_csv("data/fp_dataset.csv"); X = featurize_all(df.seq); y = df.brightness.values
L = lambda f: np.loadtxt(f"data/splits/{f}.txt", dtype=int)
tr, te = L("id30_train"), L("id30_test")
rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1).fit(X[tr], y[tr])
err = np.abs(y[te] - rf.predict(X[te]))
out = {"split": "identity_lt30", "n_test": int(len(te)), "n_train": int(len(tr))}
sc = StandardScaler().fit(X[tr])
for name, (A, B) in {"raw_features": (X[tr], X[te]), "standardized_features": (sc.transform(X[tr]), sc.transform(X[te]))}.items():
    d = cdist(B, A).min(axis=1); r = spearmanr(d, err)
    out[name] = dict(spearman_rho=float(r.statistic), p_value=float(r.pvalue))
r = json.load(open("data/results_v2.json")); r["ood_detect"] = out
json.dump(r, open("data/results_v2.json", "w"), indent=2)
json.dump(out, open("data/ood_detect_v2.json", "w"), indent=2); print(json.dumps(out, indent=1))
