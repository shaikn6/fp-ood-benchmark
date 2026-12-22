import numpy as np
AA = "ACDEFGHIKLMNPQRSTVWY"
def featurize(seq):
    n = len(seq)
    return [seq.count(a) / n for a in AA] + [float(n)]
def featurize_all(seqs):
    return np.array([featurize(s) for s in seqs])
