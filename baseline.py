import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from features import featurize_all
df = pd.read_csv("data/fp_dataset.csv")
X = featurize_all(df.seq)
L = lambda f: np.loadtxt(f"data/splits/{f}.txt", dtype=int)
splits = {"random": (L("random_train"), L("random_test")), "color_ood": (L("ood_train"), L("ood_test"))}
models = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
          "RandomForest": lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)}
res = []
for target in ["em_max", "brightness"]:
    ok = df[target].notna().values
    y = df[target].values
    for sn, (tr, te) in splits.items():
        tr, te = tr[ok[tr]], te[ok[te]]
        for mn, mk in models.items():
            m = mk().fit(X[tr], y[tr]); p = m.predict(X[te])
            res.append(dict(target=target, model=mn, split=sn, r2=float(r2_score(y[te], p)),
                            mae=float(mean_absolute_error(y[te], p)), n_train=int(len(tr)), n_test=int(len(te))))
json.dump(res, open("data/results.json", "w"), indent=2)
t = pd.DataFrame(res)
md = "| target | model | split | R² | MAE | n_train | n_test |\n|---|---|---|---|---|---|---|\n"
md += "".join(f"| {r.target} | {r.model} | {r.split} | {r.r2:.3f} | {r.mae:.3f} | {r.n_train} | {r.n_test} |\n" for r in t.itertuples())
open("RESULTS.md", "w").write("# Results\n\n" + md)
print(md)
