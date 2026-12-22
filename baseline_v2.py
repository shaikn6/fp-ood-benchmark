import json, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
from features import featurize_all
df = pd.read_csv("data/fp_dataset.csv"); X = featurize_all(df.seq)
L = lambda f: np.loadtxt(f"data/splits/{f}.txt", dtype=int)
splits = {"random": ("random_train", "random_test"), "color_ood": ("ood_train", "ood_test"),
          "identity_lt50": ("id50_train", "id50_test"), "identity_lt30": ("id30_train", "id30_test")}
models = {"Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
          "RandomForest": lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
          "Naive(mean)": lambda: DummyRegressor(strategy="mean")}
res = []
for target in ["brightness", "em_max"]:
    ok = df[target].notna().values; y = df[target].values
    for sn, (a, b) in splits.items():
        tr, te = L(a), L(b); tr, te = tr[ok[tr]], te[ok[te]]
        for mn, mk in models.items():
            p = mk().fit(X[tr], y[tr]).predict(X[te])
            res.append(dict(target=target, split=sn, model=mn, r2=float(r2_score(y[te], p)),
                            mae=float(mean_absolute_error(y[te], p)), n_train=int(len(tr)), n_test=int(len(te))))
json.dump({"baselines": res, "splits": json.load(open("data/splits_v2_info.json"))}, open("data/results_v2.json", "w"), indent=2)
print(pd.DataFrame(res).round(3).to_string(index=False))
