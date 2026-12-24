"""Locate each FP's chromophore-forming residues, FluorCode-style (alignment-free).

The GFP-family chromophore forms autocatalytically from an internal X-[YWFH]-G
triad at a strongly conserved position (avGFP: S65-Y66-G67, central Tyr at
0-indexed 65). This reproduces FluorCode's inference-time locator: find the
X-[YWFH]-G motif whose central aromatic lies nearest the conserved position,
preferring the [50,85] window. Writes data/chrom_pos.json, one entry per protein
in ft_bundle order: the three 0-indexed ungapped residue positions, or null when
no motif is found (cofactor-binding FPs) -> the head's chromophore bias is then
off and pooling is plain. No external per-residue annotations are used.
"""
import json, csv

AROM = set("YWFH")
EXPECT, LO, HI = 65, 50, 85  # conserved central-residue position and search window

bundle = json.load(open("data/ft_bundle.json"))
seqs = bundle["seq"]
ref = next(r["seq"] for r in csv.DictReader(open("data/fp_dataset.csv")) if r["name"] == "avGFP")
assert ref[64:67] == "SYG", f"avGFP triad is {ref[64:67]}, expected SYG"

def locate(s):
    cands = [p for p in range(1, len(s) - 1) if s[p] in AROM and s[p + 1] == "G"]
    if not cands:
        return None
    win = [p for p in cands if LO <= p <= HI]
    if not win:  # only a far-off spurious motif: treat as no chromophore (bias off)
        return None
    p = min(win, key=lambda p: abs(p - EXPECT))
    return [p - 1, p, p + 1]

pos = [locate(s) for s in seqs]
n = len(seqs)
hit = sum(p is not None for p in pos)
inwin = sum(1 for p in pos if p and LO <= p[1] <= HI)
ok_arom = all(s[p[1]] in AROM for p, s in zip(pos, seqs) if p)
ok_g = all(s[p[2]] == "G" for p, s in zip(pos, seqs) if p)
json.dump(pos, open("data/chrom_pos.json", "w"))
assert ok_arom and ok_g, "a located triad failed the X-[YWFH]-G check"
print(f"n={n}  located={hit} ({hit/n:.0%})  in-window={inwin}  null(no motif)={n-hit}")
print(f"all located triads are X-[YWFH]-G: {ok_arom and ok_g}")
print("avGFP self-check (expect [64,65,66]):", locate(ref))
