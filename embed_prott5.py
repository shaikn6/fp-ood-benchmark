"""Mean-pooled ProtT5-XL encoder embeddings for the 833 FPbase sequences.

A second protein-language-model family, so the out-of-distribution result does not rest on
ESM-2 alone. Runs on CPU in bfloat16 one sequence at a time: the weights dominate memory
(~2.4 GB) and this machine has little to spare, so batching buys nothing worth the risk.
Writes incrementally and skips what is already done, so an interrupted run resumes.
"""
import os
import sys
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from transformers import T5EncoderModel

MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
OUT = "data/emb/prott5_xl_emb_833.npy"
DONE = "data/emb/prott5_xl_done.npy"
MAX_RSS_GB = float(os.environ.get("MAX_RSS_GB", "6.0"))   # abort rather than exhaust the machine


def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # macOS reports bytes


df = pd.read_csv("data/fp_dataset.csv")
seqs = df.seq.tolist()
n = len(seqs)
print(f"sequences: {n}", flush=True)

os.makedirs("data/emb", exist_ok=True)
E = np.load(OUT) if os.path.exists(OUT) else np.zeros((n, 1024), dtype=np.float32)
done = np.load(DONE) if os.path.exists(DONE) else np.zeros(n, dtype=bool)
print(f"resuming with {int(done.sum())}/{n} already embedded", flush=True)

# transformers 5.x misreads ProtT5's spiece.model as a tiktoken file, so drive sentencepiece
# directly: the vocabulary is 28 tokens, one per residue, and EOS is id 1.
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(MODEL, "spiece.model"))
EOS = sp.eos_id()
model = T5EncoderModel.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
print(f"model loaded, RSS {rss_gb():.1f} GB", flush=True)

for i, s in enumerate(seqs):
    if done[i]:
        continue
    # ProtT5 expects space-separated residues, with the rare residues mapped to X.
    spaced = " ".join("X" if c in "UZOB" else c for c in str(s).strip())
    ids = sp.encode(spaced) + [EOS]
    enc = {"input_ids": torch.tensor([ids]),
           "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
    with torch.no_grad():
        h = model(**enc).last_hidden_state[0]           # (tokens, 1024)
    # ProtT5 appends </s> and prepends nothing, so drop only the final token.
    E[i] = h[:-1].float().mean(0).numpy()
    done[i] = True
    if (i + 1) % 25 == 0 or i == n - 1:
        np.save(OUT, E)
        np.save(DONE, done)
        print(f"{int(done.sum())}/{n}  RSS {rss_gb():.1f} GB", flush=True)
        if rss_gb() > MAX_RSS_GB:
            sys.exit(f"aborting: RSS {rss_gb():.1f} GB exceeds the {MAX_RSS_GB} GB budget")

np.save(OUT, E)
np.save(DONE, done)
assert done.all(), f"only {int(done.sum())}/{n} embedded"
print(f"ProtT5 embeddings saved: {E.shape} -> {OUT}", flush=True)
