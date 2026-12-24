"""Build a self-contained JSON bundle (sequences, brightness, fixed OOD splits)
for the HF-Jobs LoRA fine-tune, using the EXACT split logic of experiments_full.py."""
import json, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/fp_dataset.csv")
valid = np.where(df.brightness.notna().values)[0]          # global idx of the 593 subset
bdf = df.iloc[valid].reset_index(drop=True)
y = bdf.brightness.to_numpy(float)
g2s = {g: s for s, g in enumerate(valid)}
load_idx = lambda fn: np.array([g2s[g] for g in np.loadtxt(fn, dtype=int).ravel()])

splits = {}
splits["color_ood"] = (np.where(bdf.em_max.values <= 565)[0], np.where(bdf.em_max.values > 565)[0])
for thr in (50, 30):
    splits[f"identity_lt{thr}"] = (load_idx(f"data/splits/id{thr}_train.txt"),
                                   load_idx(f"data/splits/id{thr}_test.txt"))
ID = np.load("data/identity_matrix.npy"); assert ID.shape == (593, 593)
D = 1 - ID; D = (D + D.T) / 2; np.fill_diagonal(D, 0)
groups = fcluster(linkage(squareform(D, checks=False), method="single"), t=0.60, criterion="distance")
ftr, fte = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(np.zeros(len(y)), y, groups))
splits["family_cluster"] = (ftr, fte)

bundle = {"seq": bdf.seq.tolist(), "brightness": y.tolist(),
          "em_max": bdf.em_max.tolist(),
          "splits": {k: {"train": np.asarray(tr).tolist(), "test": np.asarray(te).tolist()}
                     for k, (tr, te) in splits.items()}}
json.dump(bundle, open("data/ft_bundle.json", "w"))

# sanity: sizes must match the paper
for k, (tr, te) in splits.items():
    assert len(set(tr) & set(te)) == 0, f"{k} overlap!"
    print(f"{k:16s} train={len(tr):3d} test={len(te):3d}")
print("593 subset, bundle written to data/ft_bundle.json")
