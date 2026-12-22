# Mean-pooled ESM-2 embeddings for all 833 proteins (same pooling as colab_upload/esm2_colab.py), cached to disk.
import sys, os, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
df = pd.read_csv("data/fp_dataset.csv"); seqs = df.seq.tolist()
for tag, name in [("esm2_150M","facebook/esm2_t30_150M_UR50D"),("esm2_650M","facebook/esm2_t33_650M_UR50D")]:
    out = f"data/emb/{tag}.npy"
    if os.path.exists(out): print("cached", out); continue
    tok = AutoTokenizer.from_pretrained(name); mdl = AutoModel.from_pretrained(name).eval()
    order = np.argsort([len(s) for s in seqs]); E = [None]*len(seqs)
    with torch.no_grad():
        for i in range(0, len(seqs), 8):
            idx = order[i:i+8]
            enc = tok([seqs[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=400)
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float().clone(); m[:,0,:] = 0
            e = ((h*m).sum(1)/m.sum(1).clamp(min=1)).numpy()
            for k,j in enumerate(idx): E[j] = e[k]
            if i % 80 == 0: print(tag, i, len(seqs), flush=True)
    np.save(out, np.stack(E)); print("saved", out, np.stack(E).shape, flush=True)
