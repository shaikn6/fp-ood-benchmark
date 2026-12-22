import numpy as np, pandas as pd, os
df = pd.read_csv("data/fp_dataset.csv")
os.makedirs("data/splits", exist_ok=True)
color = np.where(df.em_max < 485, "blue", np.where(df.em_max <= 565, "green", "red"))
df["color"] = color
rng = np.random.RandomState(42)
perm = rng.permutation(len(df)); k = int(0.8 * len(df))
np.savetxt("data/splits/random_train.txt", np.sort(perm[:k]), fmt="%d")
np.savetxt("data/splits/random_test.txt", np.sort(perm[k:]), fmt="%d")
np.savetxt("data/splits/ood_train.txt", np.where(color != "red")[0], fmt="%d")
np.savetxt("data/splits/ood_test.txt", np.where(color == "red")[0], fmt="%d")
print(pd.Series(color).value_counts().to_dict())
