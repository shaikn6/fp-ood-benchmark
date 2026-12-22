# ESM-2 out-of-distribution test for fluorescent-protein brightness prediction.
# Run on Google Colab with a GPU runtime (Runtime > Change runtime type > GPU).
# It compares composition features vs ESM-2 embeddings on the SAME splits used in the paper,
# so the only variable is the representation. Prints a table and saves esm2_results.json.
#
# BEFORE running: upload these 5 files (left panel > Files > Upload, or files.upload()):
#   fp_dataset.csv, id50_train.txt, id50_test.txt, id30_train.txt, id30_test.txt
# (from /Users/izaaz95/research/fp-ood-benchmark/  — data/fp_dataset.csv and data/splits/*)

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# ---- 1. Data: the 593 brightness-labeled proteins, in CSV order ----
df = pd.read_csv("fp_dataset.csv")
bdf = df[df["brightness"].notna()].reset_index(drop=True)
assert len(bdf) == 593, f"expected 593 brightness rows, got {len(bdf)} — re-fetch fp_dataset.csv"
y = bdf["brightness"].to_numpy(float)
seqs = bdf["seq"].tolist()
em = bdf["em_max"].to_numpy(float)

# ---- 2. The same splits as the paper (indices into the 593-row subset) ----
def load_idx(fn):
    return np.loadtxt(fn, dtype=int).ravel()

splits = {}
rng = np.random.RandomState(42)
perm = rng.permutation(len(bdf)); ntest = int(0.2 * len(bdf))
splits["random"] = (perm[ntest:], perm[:ntest])
red = np.where(em > 565)[0]; rest = np.where(em <= 565)[0]
splits["color_ood"] = (rest, red)
splits["identity_lt50"] = (load_idx("id50_train.txt"), load_idx("id50_test.txt"))
splits["identity_lt30"] = (load_idx("id30_train.txt"), load_idx("id30_test.txt"))
for k, (tr, te) in splits.items():
    assert len(tr) + len(te) <= 593 and max(te.max(), tr.max()) < 593, f"bad indices in {k}"

# ---- 3a. Composition features (21-dim), to reproduce the baseline on these splits ----
AA = "ACDEFGHIKLMNPQRSTVWY"
def comp(s):
    s = "".join(c for c in s.upper() if c in AA); n = max(len(s), 1)
    return [s.count(a) / n for a in AA] + [float(len(s))]
Xcomp = np.array([comp(s) for s in seqs])

# ---- 3b. ESM-2 embeddings (mean-pooled, GPU) ----
import torch
from transformers import AutoTokenizer, AutoModel
MODEL = "facebook/esm2_t30_150M_UR50D"   # bump to esm2_t33_650M_UR50D if the GPU has room
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, "| model:", MODEL)
tok = AutoTokenizer.from_pretrained(MODEL)
mdl = AutoModel.from_pretrained(MODEL).to(dev).eval()
embs = []
with torch.no_grad():
    B = 8
    for i in range(0, len(seqs), B):
        enc = tok(seqs[i:i+B], return_tensors="pt", padding=True, truncation=True, max_length=400).to(dev)
        out = mdl(**enc).last_hidden_state           # (B, L, H)
        mask = enc["attention_mask"].unsqueeze(-1).float().clone()
        mask[:, 0, :] = 0                            # drop CLS; EOS stays masked where padding is
        emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        embs.append(emb.cpu().numpy())
        if i % 80 == 0:
            print(f"  embedded {i+len(enc['attention_mask'])}/{len(seqs)}")
Xesm = np.concatenate(embs, 0)
print("ESM-2 embedding shape:", Xesm.shape)

# ---- 4. Train + evaluate brightness on every split, both feature sets ----
def run(X):
    res = {}
    for sp, (tr, te) in splits.items():
        row = {}
        for name, m in [("Ridge", Ridge()),
                        ("RandomForest", RandomForestRegressor(random_state=42)),
                        ("Naive", DummyRegressor(strategy="mean"))]:
            m.fit(X[tr], y[tr]); p = m.predict(X[te])
            row[name] = {"r2": float(r2_score(y[te], p)), "mae": float(mean_absolute_error(y[te], p))}
        row["n_train"], row["n_test"] = int(len(tr)), int(len(te))
        res[sp] = row
    return res

out = {"composition": run(Xcomp), "esm2_" + MODEL.split("/")[-1]: run(Xesm)}
json.dump(out, open("esm2_results.json", "w"), indent=2)

# ---- 5. Readable table ----
print("\nTARGET = brightness   (R2 / MAE,  lower MAE better; R2<0 = worse than the mean)")
hdr = "%-16s %-18s %-18s %-18s" % ("split", "Ridge", "RandomForest", "Naive(mean)")
for feat, r in out.items():
    print("\n### features:", feat)
    print(hdr)
    for sp, row in r.items():
        f = lambda k: "%.3f/%.1f" % (row[k]["r2"], row[k]["mae"])
        print("%-16s %-18s %-18s %-18s" % (sp, f("Ridge"), f("RandomForest"), f("Naive")))
print("\nSaved esm2_results.json. Download it (Files panel) and send me the two tables.")
print("Key question: does ESM-2 beat the mean baseline on identity_lt30 / identity_lt50, or collapse like composition?")
