"""Does FluorCode's evaluation convention, not the model, explain its reported robustness?

FluorCode's robust number is a *pooled Pearson r* (~0.90) under MMseqs2 >=50%-identity
GroupKFold (~20 folds). MMseqs2 default clustering is representative-based (non-transitive):
a member need only be >=0.5 to its cluster representative, so some >50%-identical pairs can
straddle train/test even under GroupKFold -- an easier split than transitive single-linkage.

We approximate their convention with FROZEN 650M embeddings (no fine-tuning, no chromophore
head) under three protocols and compare the same three readouts on the pooled out-of-fold
predictions: pooled Pearson r (their metric), pooled R^2 in the paper's naive-floor convention,
and pooled MAE vs the per-fold-train mean. If a frozen model stays at low r under both the
representative and the random split, the convention is ruled out on our data; if r jumps, the
clustering rule matters and we report both. This is an approximation of their protocol, not a
byte-for-byte replication (they use MMseqs2 and a different model).
"""
import json, csv
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

rows = list(csv.DictReader(open("data/fp_dataset.csv")))
bidx = [i for i, r in enumerate(rows) if r.get("brightness", "").strip() not in ("", "NA", "nan")]
y = np.array([float(rows[i]["brightness"]) for i in bidx])
E = np.load("data/emb/esm2_650M.npy")[bidx].astype(np.float32)  # (593,1280) brightness subset
S = np.load("data/identity_matrix.npy")                          # (593,593) aligned to bidx order
assert len(E) == len(y) == S.shape[0], (len(E), len(y), S.shape)
n = len(y)


def representative_clusters(thr):
    """Greedy representative clustering (MMseqs2-style, non-transitive): each member is
    >=thr to its representative, but members of one cluster need not be >=thr to each other,
    so some >=thr pairs can land in different clusters -- a looser split than single-linkage."""
    reps, g = [], np.full(n, -1)
    for i in range(n):
        for r in reps:
            if S[i, r] >= thr:
                g[i] = r; break
        if g[i] == -1:
            reps.append(i); g[i] = i
    return g


def pearson(a, c):
    return float(np.corrcoef(a, c)[0, 1])


def cv(splits):
    oof = np.full(n, np.nan); oof_naive = np.full(n, np.nan); within = []
    for tr, te in splits:
        m = RandomForestRegressor(n_estimators=300, n_jobs=4, random_state=0).fit(E[tr], y[tr])
        oof[te] = m.predict(E[te]); oof_naive[te] = y[tr].mean(); within.append(pearson(y[te], oof[te]))
    ss_res = float(np.sum((y - oof) ** 2)); ss_tot = float(np.sum((y - oof_naive) ** 2))
    return {"pooled_pearson_r": round(pearson(y, oof), 3),
            "pooled_r2_vs_naive": round(1 - ss_res / ss_tot, 3),
            "pooled_mae": round(float(np.mean(np.abs(y - oof))), 2),
            "naive_mae": round(float(np.mean(np.abs(y - oof_naive))), 2),
            "within_fold_r_mean": round(float(np.mean(within)), 3),
            "within_fold_r_sd": round(float(np.std(within)), 3)}


out = {}
g = representative_clusters(0.50)
nc = len(set(g)); kg = min(20, nc)
out["representative_50pct_groupkfold20"] = {"n_clusters": nc, "n_folds": int(kg),
    **cv(GroupKFold(n_splits=kg).split(E, y, g))}
out["random_kfold20"] = cv(KFold(n_splits=20, shuffle=True, random_state=0).split(E))

for name, r in out.items():
    print(name)
    for k, v in r.items(): print(f"    {k:22s} {v}")
json.dump(out, open("data/fluorcode_protocol.json", "w"), indent=2)
print("wrote data/fluorcode_protocol.json")
