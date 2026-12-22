"""v2 splits on brightness-labeled rows: sequence-identity holdouts (<50%, <30%) and a lineage check.
Identity = identical columns of a semi-global alignment / shorter length (nwid.c). Indices refer to rows of fp_dataset.csv."""
import ctypes, json, os, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

def identity_matrix(seqs, cache="data/identity_matrix.npy"):
    if os.path.exists(cache):
        M = np.load(cache)
        if M.shape[0] == len(seqs): return M
    lib = ctypes.CDLL(os.path.abspath("libnwid.dylib"))
    enc = [s.encode() for s in seqs]; cat = b"".join(enc)
    ln = np.array([len(s) for s in enc], dtype=np.int32); off = np.concatenate([[0], np.cumsum(ln)[:-1]]).astype(np.int32)
    out = np.zeros((len(seqs), len(seqs)))
    P = ctypes.c_void_p
    lib.allpairs.argtypes = [ctypes.c_char_p, P, P, ctypes.c_int, P]
    lib.allpairs(cat, off.ctypes.data, ln.ctypes.data, len(seqs), out.ctypes.data)
    np.save(cache, out); return out

def identity_split(S, t, frac=0.2, seed=42):
    """Whole single-linkage clusters (edges: identity >= t) go to test until ~frac of rows.
    Guarantee: every test seq has identity < t to every train seq."""
    n = len(S)
    nc, lab = connected_components(csr_matrix(S >= t), directed=False)
    sizes = np.bincount(lab)
    rng = np.random.RandomState(seed); order = rng.permutation(nc)
    target = int(frac * n); test_c, tot = [], 0
    for c in order:
        if tot + sizes[c] <= target * 1.25 and sizes[c] <= target:  # skip clusters that would blow the budget
            test_c.append(c); tot += sizes[c]
        if tot >= target: break
    te = np.isin(lab, test_c)
    return np.where(~te)[0], np.where(te)[0], dict(n_clusters=int(nc), largest_cluster=int(sizes.max()), test_clusters=len(test_c))

if __name__ == "__main__":
    df = pd.read_csv("data/fp_dataset.csv")
    idx = np.where(df.brightness.notna().values)[0]          # global row ids with brightness
    S = identity_matrix(df.seq.values[idx].tolist())
    os.makedirs("data/splits", exist_ok=True)
    info = {}
    for t in (0.5, 0.3):
        tr, te, meta = identity_split(S, t)
        mx = S[np.ix_(te, tr)].max()                           # verify the guarantee
        assert mx < t, (t, mx)
        meta.update(max_test_train_identity=float(mx), n_train=len(tr), n_test=len(te))
        info[f"identity_lt{int(t*100)}"] = meta
        np.savetxt(f"data/splits/id{int(t*100)}_train.txt", idx[tr], fmt="%d")
        np.savetxt(f"data/splits/id{int(t*100)}_test.txt", idx[te], fmt="%d")
    # Lineage/family: FPbase raw export only has uuid,name,slug,seq,ipg_id,genbank,uniprot,pdb,agg,switch_type,states,transitions,doi.
    raw = json.load(open("data/fpbase_raw.json"))
    keys = sorted({k for r in raw for k in r})
    info["family_lineage"] = dict(skipped=True, reason="no parent/lineage/ancestor field in fpbase_raw.json", raw_keys=keys)
    json.dump(info, open("data/splits_v2_info.json", "w"), indent=2)
    print(json.dumps({k: {a: b for a, b in v.items() if a != "raw_keys"} for k, v in info.items()}, indent=1))
