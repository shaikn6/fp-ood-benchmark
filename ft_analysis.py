"""Reproduce the fine-tuned-ESM-2 statistics quoted in sections 6.7, 6.10 and 6.11
from the committed per-job result JSONs. Writes data/ft_analysis.json.

Covers: Table 9 (chromophore vs generic 650M ensemble Spearman and top-10, 3 seeds),
the per-seed R2 and Spearman deltas with the family paired t, the five-seed robustness
note, and Table 10's fine-tuned 650M Pearson r (random per-seed mean, identity<50%)."""
import json, math
import numpy as np

G3 = json.load(open("data/ft_esm2_t33_650M_UR50D_6b2c153cb24e6835cb6209ba.json"))["results"]  # seeds 42,43,44
G2 = json.load(open("data/ft_esm2_t33_650M_UR50D_s4546.json"))["results"]                       # seeds 45,46
C3 = json.load(open("data/ft_esm2_t33_650M_UR50D_chromo.json"))["results"]                       # chromo 42,43,44
SH = ["42", "43", "44"]


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])

def hyper(hits, N, K):  # P(>= hits of top-K retrieved are truly top-K)
    return float(sum(math.comb(K, x) * math.comb(N - K, K - x) for x in range(hits, K + 1)) / math.comb(N, K))

def ensemble(res, sp, seeds):
    d = {s: res[sp][s] for s in seeds if s in res[sp]}
    yt = list(d.values())[0]["y_true"]
    return np.array(yt), np.mean([v["y_pred"] for v in d.values()], axis=0)

def rank_block(res, sp, seeds):
    yt, ens = ensemble(res, sp, seeds)
    top = len(set(np.argsort(ens)[-10:]) & set(np.argsort(yt)[-10:]))
    return {"spearman": round(spearman(yt, ens), 3), "top10": top, "top10_p": round(hyper(top, len(yt), 10), 3)}


out = {"table9_rank": {}, "per_seed_r2_delta": {}, "per_seed_spearman_delta": {},
       "family_paired_t": None, "five_seed_note": {}, "table10_finetune_pearson": {}}

# Table 9: ensemble rank for generic vs chromophore, 3 shared seeds
for sp in ["color_ood", "identity_lt50", "identity_lt30", "family_cluster"]:
    out["table9_rank"][sp] = {"generic": rank_block(G3, sp, SH), "chromo": rank_block(C3, sp, SH)}

# per-seed chromo-minus-generic deltas (R2 and Spearman) on the three shared seeds
for sp in ["color_ood", "identity_lt50", "family_cluster"]:
    dr2 = [C3[sp][s]["r2"] - G3[sp][s]["r2"] for s in SH]
    drho = [C3[sp][s]["spearman"] - G3[sp][s]["spearman"] for s in SH]
    out["per_seed_r2_delta"][sp] = [round(x, 3) for x in dr2]
    out["per_seed_spearman_delta"][sp] = [round(x, 3) for x in drho]

fam = out["per_seed_r2_delta"]["family_cluster"]
t = float(np.mean(fam) / (np.std(fam, ddof=1) / math.sqrt(len(fam))))
out["family_paired_t"] = {"mean_delta": round(float(np.mean(fam)), 3), "t": round(t, 2), "df": len(fam) - 1}

# five-seed note (generic 650M): color ensemble rho, id50 top-10, color per-seed R2 mean/sd
g5 = {**G3["color_ood"], **G2["color_ood"]}
out["five_seed_note"] = {
    "color_spearman_5seed": rank_block({"color_ood": g5}, "color_ood", list(g5))["spearman"],
    "identity_lt50_top10_5seed": rank_block({"identity_lt50": {**G3["identity_lt50"], **G2["identity_lt50"]}},
                                            "identity_lt50", list({**G3["identity_lt50"], **G2["identity_lt50"]}))["top10"],
    "color_r2_mean": round(float(np.mean([v["r2"] for v in g5.values()])), 2),
    "color_r2_sd": round(float(np.std([v["r2"] for v in g5.values()])), 2)}

# Table 10 fine-tuned 650M Pearson r: random (per-seed mean, seeds differ) and identity<50% (per-seed mean)
for sp, key in [("random", "random_per_seed_mean"), ("identity_lt50", "identity_lt50_per_seed_mean")]:
    d = {**G3[sp], **G2[sp]}
    out["table10_finetune_pearson"][key] = round(float(np.mean([pearson(v["y_true"], v["y_pred"]) for v in d.values()])), 3)

json.dump(out, open("data/ft_analysis.json", "w"), indent=2)
print(json.dumps(out, indent=2))
