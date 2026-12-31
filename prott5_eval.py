"""Frozen ProtT5-XL embeddings against frozen ESM-2 650M on the same five splits.

A second protein-language-model family, trained on a different corpus with a different
objective, so the out-of-distribution finding does not rest on ESM-2 alone. The random split
is the gate: if ProtT5 does not reach ESM-2's in-distribution range, the embeddings are wrong
and nothing else here is worth reading.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor

df = pd.read_csv("data/fp_dataset.csv")
valid = np.where(df.brightness.notna().values)[0]
g2s = {g: s for s, g in enumerate(valid)}            # global row -> labelled-subset row
y = np.array(json.load(open("data/ft_bundle.json"))["brightness"], float)

REPS = {"ProtT5-XL": "data/emb/prott5_xl_emb_833.npy",
        "ESM-2 650M": "data/emb/esm2_650M.npy"}

splits = {k: (np.array(v["train"]), np.array(v["test"]))
          for k, v in json.load(open("data/ft_bundle.json"))["splits"].items()}
# The bundle omits the random control, so rebuild it from the released split files.
load = lambda fn: np.array([g2s[g] for g in np.loadtxt(fn, dtype=int).ravel() if g in g2s])
splits["random"] = (load("data/splits/random_train.txt"), load("data/splits/random_test.txt"))

ORDER = ["random", "color_ood", "family_cluster", "identity_lt50", "identity_lt30"]
rows = []
for name, path in REPS.items():
    E = np.load(path)[valid]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    for sp in ORDER:
        tr, te = splits[sp]
        Etr, Ete, ytr, yte = E[tr], E[te], y[tr], y[te]
        m, med = ytr.mean(), np.median(ytr)
        den = ((yte - yte.mean()) ** 2).sum()
        models = {"ridge": RidgeCV(alphas=np.logspace(-2, 4, 25)),
                  "rf": RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=-1),
                  "knn5": KNeighborsRegressor(n_neighbors=5, metric="cosine")}
        for mn, mdl in models.items():
            yp = mdl.fit(Etr, ytr).predict(Ete)
            rho = spearmanr(yte, yp).statistic
            rows.append(dict(rep=name, split=sp, model=mn,
                             r2=1 - ((yte - yp) ** 2).sum() / den,
                             mae=np.abs(yte - yp).mean(),
                             rho=0.0 if not np.isfinite(rho) else rho,
                             naive_r2=1 - ((yte - m) ** 2).sum() / den,
                             naive_mae=np.abs(yte - m).mean(),
                             naive_med_mae=np.abs(yte - med).mean()))

out = pd.DataFrame(rows)
out.to_csv("data/prott5_vs_esm2_frozen.csv", index=False)

for sp in ORDER:
    s = out[out.split == sp]
    r = s.iloc[0]
    print(f"\n=== {sp}   floor R2 {r.naive_r2:+.3f} | naive MAE mean {r.naive_mae:.2f} "
          f"median {r.naive_med_mae:.2f} ===")
    for rep in REPS:
        for _, x in s[s.rep == rep].iterrows():
            flag = " <-- beats both MAE floors" if x.mae < min(r.naive_mae, r.naive_med_mae) else ""
            print(f"   {rep:11s} {x.model:5s} R2={x.r2:+8.3f}  MAE={x.mae:6.2f}  rho={x.rho:+.3f}{flag}")

best = out[out.split == "random"].groupby("rep").r2.max()
print("\nSANITY GATE (random-split best R2):")
for rep, v in best.items():
    print(f"   {rep:11s} {v:+.3f}")
gap = best.get("ESM-2 650M", np.nan) - best.get("ProtT5-XL", np.nan)
print(f"   gap = {gap:+.3f} -> "
      + ("ProtT5 embeddings look sound; OOD rows below are readable"
         if best.get("ProtT5-XL", -9) > 0.20 else
         "ProtT5 in-distribution skill is TOO LOW; treat its OOD rows as unverified"))
print("\nwrote data/prott5_vs_esm2_frozen.csv")
