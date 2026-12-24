"""Local robustness analyses on frozen 650M embeddings (no GPU):
(A) family-split sensitivity: does the OOD collapse persist across clustering
    identity thresholds? grouped whole-cluster holdout at t in {0.3..0.6}.
(B) learning curve: OOD R2/MAE vs training fraction on the family split, to show
    whether more data (item 6) would plausibly help.
Writes data/improve_local.json.
"""
import json, csv, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

rows = list(csv.DictReader(open("data/fp_dataset.csv")))
bidx = [i for i, r in enumerate(rows) if r.get("brightness", "").strip() not in ("", "NA", "nan")]
y = np.array([float(rows[i]["brightness"]) for i in bidx])
E = np.load("data/emb/esm2_650M.npy")[bidx]           # (593, 1280) frozen 650M, brightness subset
S = np.load("data/identity_matrix.npy")                # (593, 593) pairwise % identity
assert E.shape[0] == len(y) == S.shape[0], (E.shape, len(y), S.shape)

def components(thr, seed=42):
    """Single-linkage clusters with an edge when identity >= thr; hold whole clusters out to ~20%."""
    n = len(y); parent = list(range(n))
    def find(a):
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    ii, jj = np.where(np.triu(S >= thr, 1))
    for a, b in zip(ii, jj): parent[find(a)] = find(b)
    clusters = {}
    for i in range(n): clusters.setdefault(find(i), []).append(i)
    cl = list(clusters.values()); rng = np.random.RandomState(seed); rng.shuffle(cl)
    test, i = [], 0
    while len(test) < 0.2 * n and i < len(cl): test += cl[i]; i += 1
    test = set(test); train = [k for k in range(n) if k not in test]
    return np.array(train), np.array(sorted(test)), len(cl)

def rf_fit(tr, te):
    m = RandomForestRegressor(n_estimators=300, n_jobs=4, random_state=0).fit(E[tr], y[tr])
    p = m.predict(E[te]); c = np.full(len(te), y[tr].mean())
    return (round(float(r2_score(y[te], p)), 3), round(float(mean_absolute_error(y[te], p)), 2),
            round(float(r2_score(y[te], c)), 3), round(float(mean_absolute_error(y[te], c)), 2))

out = {"family_sensitivity": {}, "learning_curve": {}}
print("=== (A) family-split sensitivity (frozen 650M RandomForest) ===")
print(f"{'thresh':>7} {'nclust':>6} {'ntest':>6} {'R2':>7} {'floorR2':>8} {'MAE':>6} {'naiveMAE':>8}")
for t in [0.3, 0.4, 0.5, 0.6]:
    tr, te, nc = components(t)
    r2, mae, fr2, fmae = rf_fit(tr, te)
    out["family_sensitivity"][f"id{int(t*100)}"] = {"n_clusters": nc, "n_test": len(te),
        "r2": r2, "floor_r2": fr2, "mae": mae, "naive_mae": fmae}
    print(f"{t:>7.2f} {nc:>6} {len(te):>6} {r2:>+7.3f} {fr2:>+8.3f} {mae:>6.2f} {fmae:>8.2f}")

print("\n=== (B) learning curve on the family split (held clusters at 0.40) ===")
tr, te, _ = components(0.40)
print(f"{'frac':>5} {'ntrain':>6} {'R2':>7} {'floorR2':>8} {'MAE':>6} {'naiveMAE':>8}")
rng = np.random.RandomState(0)
for frac in [0.25, 0.5, 0.75, 1.0]:
    k = int(len(tr) * frac); sub = tr if frac == 1.0 else rng.choice(tr, k, replace=False)
    r2, mae, fr2, fmae = rf_fit(sub, te)
    out["learning_curve"][f"{frac:.2f}"] = {"n_train": int(k), "r2": r2, "floor_r2": fr2, "mae": mae, "naive_mae": fmae}
    print(f"{frac:>5.2f} {k:>6} {r2:>+7.3f} {fr2:>+8.3f} {mae:>6.2f} {fmae:>8.2f}")

json.dump(out, open("data/improve_local.json", "w"), indent=2)
print("\nwrote data/improve_local.json")
