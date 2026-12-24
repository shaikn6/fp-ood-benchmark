# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch", "transformers>=4.44", "peft>=0.11", "scikit-learn",
#   "numpy", "pandas", "huggingface_hub", "accelerate", "safetensors",
# ]
# ///
"""LoRA fine-tune of ESM-2 for fluorescent-protein brightness under OOD splits.

Runs on HF Jobs GPU. Downloads the fixed-split bundle from a private dataset,
fine-tunes (LoRA on attention projections + a learned attention-pooling head),
evaluates R2/MAE per split against the naive train-mean floor, and uploads
results back to the dataset. Model size is argv[1] (default 650M).

Usage on HF Jobs:
  hf jobs uv run --flavor a10g-large --secrets HF_TOKEN hf_ft.py facebook/esm2_t33_650M_UR50D
"""
import os, sys, json, time, numpy as np, torch, torch.nn as nn
from huggingface_hub import hf_hub_download, upload_file
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model
from sklearn.metrics import r2_score, mean_absolute_error

MODEL = sys.argv[1] if len(sys.argv) > 1 else "facebook/esm2_t33_650M_UR50D"
SEEDS = [int(s) for s in os.environ.get("FT_SEEDS", "42,43,44").split(",")]
SPLITS = os.environ.get("FT_SPLITS", "identity_lt30,color_ood,identity_lt50,family_cluster,random").split(",")
MAXLEN, EPOCHS = int(os.environ.get("FT_MAXLEN","400")), int(os.environ.get("FT_EPOCHS", "30"))
SMOKE = os.environ.get("FT_SMOKE") == "1"  # skip result upload during local smoke test
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DS = "9mark9/fp-ood-ft-data"
tag = MODEL.split("/")[-1] + os.environ.get("FT_OUT_SUFFIX", "")
print(f"[cfg] model={MODEL} device={DEV} bf16={torch.cuda.is_available()}", flush=True)

b = json.load(open(hf_hub_download(DS, "ft_bundle.json", repo_type="dataset")))
seqs = np.array(b["seq"], dtype=object); y = np.array(b["brightness"], float)
SPL = b["splits"]
def rand_split(seed):
    p = np.random.RandomState(seed).permutation(len(y)); nt = int(0.2 * len(y)); return p[nt:], p[:nt]

HEAD = os.environ.get("FT_HEAD", "generic")  # generic | chromo | wrongpos (FluorCode-style chromophore bias)
CHROM = b.get("chrom_pos")  # per-protein [i,j,k] triad (0-indexed residues) or None
assert HEAD == "generic" or CHROM is not None, "FT_HEAD set but bundle lacks chrom_pos"
def wrong_triad(tri, L):  # control: same bias magnitude at a deterministically non-chromophore position
    c = min(tri[1] + 40, L - 2); return [c - 1, c, c + 1]

tok = AutoTokenizer.from_pretrained(MODEL)

class Net(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.enc = base; d = base.config.hidden_size
        self.q = nn.Parameter(torch.randn(d) * 0.02)
        self.proj = nn.Linear(d, d)
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))
        self.d = d
        if HEAD != "generic": self.chrom_bias = nn.Parameter(torch.tensor(3.0))  # FluorCode init
    def forward(self, ids, mask, chrom=None):
        with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state  # [B,L,D] bf16
        h = h.float()                                                           # fp32 pooling + head
        s = (self.proj(h) @ self.q) / self.d ** 0.5                            # [B,L]
        if chrom is not None and HEAD != "generic": s = s + self.chrom_bias * chrom  # bias toward chromophore
        s = s.masked_fill(mask == 0, -1e4)
        w = s.softmax(-1).unsqueeze(-1)
        return self.head((w * h).sum(1)).squeeze(-1)                            # [B]

def batches(idx, bs, shuffle, seed=0):
    idx = np.array(idx)
    if shuffle: idx = np.random.RandomState(seed).permutation(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]

def encode(ix):
    t = tok(list(seqs[ix]), padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt")
    ids, am = t["input_ids"], t["attention_mask"]
    cm = torch.zeros_like(am, dtype=torch.float32)
    if HEAD != "generic":
        L = ids.shape[1]
        for r, i in enumerate(ix):
            tri = CHROM[int(i)]
            if tri is None: continue  # cofactor FP / no motif: bias stays off, plain pooling
            if HEAD == "wrongpos": tri = wrong_triad(tri, len(seqs[int(i)]))
            for p in tri:
                tp = p + 1  # ESM-2 prepends a CLS token, so residue p is token p+1
                if 0 <= tp < L and am[r, tp] == 1: cm[r, tp] = 1.0
    return ids.to(DEV), am.to(DEV), cm.to(DEV)

def train_eval(tr, te, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    # in-distribution 10% val for early stopping (as a practitioner would)
    perm = np.random.RandomState(seed).permutation(tr); nv = max(8, int(0.1 * len(tr)))
    va, tr2 = perm[:nv], perm[nv:]
    mu, sd = y[tr2].mean(), y[tr2].std() + 1e-8
    base = AutoModel.from_pretrained(MODEL)
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                      target_modules=["query", "key", "value", "dense"], bias="none")
    base = get_peft_model(base, lora)
    net = Net(base).to(DEV)  # params stay fp32; bf16 only around the encoder
    head_params = list(net.proj.parameters()) + list(net.head.parameters()) + [net.q]
    if HEAD != "generic": head_params.append(net.chrom_bias)
    opt = torch.optim.AdamW([
        {"params": [p for n, p in net.named_parameters() if "enc" in n and p.requires_grad], "lr": 2e-4},
        {"params": head_params, "lr": 1e-3},
    ], weight_decay=0.01)
    bs = 16 if "3B" not in MODEL else 4
    best, best_state, ep = 1e9, None, 0
    for ep in range(EPOCHS):
        net.train()
        for bi in batches(tr2, bs, True, seed + ep):
            ids, m, cm = encode(bi); t = torch.tensor((y[bi] - mu) / sd, dtype=torch.float32, device=DEV)
            loss = nn.functional.l1_loss(net(ids, m, cm), t)
            opt.zero_grad(); loss.backward(); opt.step()
        vm = evaluate(net, va, mu, sd)[1]
        if vm < best - 1e-4: best, best_state = vm, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"    ep{ep} val_mae={vm:.2f} best={best:.2f}", flush=True)
        # no early-stop break: train the full fixed budget, restore best-val checkpoint at the end
        # (a patience break on the ~47-protein val set was the dominant seed-to-seed variance source)
    if best_state: net.load_state_dict(best_state)
    return evaluate(net, te, mu, sd) + (ep + 1,)

@torch.no_grad()
def evaluate(net, ix, mu, sd):
    net.eval(); preds = []
    for bi in batches(ix, 16, False):
        ids, m, cm = encode(bi)
        preds.append(net(ids, m, cm).float().cpu().numpy())
    p = np.concatenate(preds) * sd + mu
    return float(r2_score(y[ix], p)), float(mean_absolute_error(y[ix], p)), p

def spearman(a, b):  # rank-Pearson; brightness is continuous so ties are negligible
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

res = {"model": MODEL, "head": HEAD, "results": {}}
t0 = time.time()
for sp in SPLITS:
    res["results"][sp] = {}
    for seed in SEEDS:
        tr, te = rand_split(seed) if sp == "random" else (np.array(SPL[sp]["train"]), np.array(SPL[sp]["test"]))
        assert len(set(tr) & set(te)) == 0
        const = np.full(len(te), y[tr].mean())
        naive = float(mean_absolute_error(y[te], const))
        naive_r2 = float(r2_score(y[te], const))
        r2, mae, preds, eps = train_eval(tr, te, seed)
        res["results"][sp][seed] = {"r2": r2, "mae": mae, "naive_mae": naive, "naive_r2": naive_r2,
                                     "spearman": spearman(y[te], preds), "epochs": eps,
                                     "n_train": int(len(tr)), "n_test": int(len(te)),
                                     "y_true": [float(v) for v in y[te]],
                                     "y_pred": [float(v) for v in preds],
                                     "test_idx": [int(v) for v in te]}
        print(f"[{sp} seed{seed}] R2={r2:.3f} MAE={mae:.2f} naive={naive:.2f} ({eps} ep)", flush=True)
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        json.dump(res, open(f"ft_{tag}.json", "w"))
        if not SMOKE:
            upload_file(path_or_fileobj=f"ft_{tag}.json", path_in_repo=f"results/ft_{tag}.json",
                        repo_id=DS, repo_type="dataset")
res["mins"] = round((time.time() - t0) / 60, 1)
json.dump(res, open(f"ft_{tag}.json", "w"))
if not SMOKE:
    upload_file(path_or_fileobj=f"ft_{tag}.json", path_in_repo=f"results/ft_{tag}.json", repo_id=DS, repo_type="dataset")
print("\n=== SUMMARY (R2 vs naiveR2 / MAE vs naiveMAE / Spearman) ===", flush=True)
for sp in SPLITS:
    xs = res["results"][sp]
    mr = np.mean([v["r2"] for v in xs.values()]); mm = np.mean([v["mae"] for v in xs.values()])
    nr = np.mean([v["naive_r2"] for v in xs.values()]); nv = np.mean([v["naive_mae"] for v in xs.values()])
    rho = np.mean([v["spearman"] for v in xs.values()])
    print(f"  {sp:16s} R2={mr:+.3f}(floor {nr:+.3f})  MAE={mm:.2f}(naive {nv:.2f})  rho={rho:+.3f}", flush=True)
print(f"[done] {res['mins']} min", flush=True)
