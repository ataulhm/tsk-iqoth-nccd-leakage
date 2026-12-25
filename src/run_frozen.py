"""Stage A: frozen DenseNet121 features (padded images) -> PCA-64 -> classifiers; naive vs grouped CV.
Resumable: (model, protocol, seed, fold) already in oof_stageA.csv are skipped."""
import numpy as np
import pandas as pd

from common import CACHE, OUT, SEEDS, PROTOCOLS, append_csv, done_keys, load_groups, load_manifest, oof_frame
from frozen import fit_predict, reduce, splits

MODELS = ["TSK-R4", "TSK-R8", "TSK-R16", "LogReg", "SVM", "RF", "MLP"]
PCA_DIM = 64

man, grp = load_manifest(), load_groups()
# 1,024-d frozen DenseNet121 features of the padded images (made by features.py)
X = np.load(CACHE / "features_pad.npy")
y, g = man.y.to_numpy(), grp.g.to_numpy()
oof_path, info_path = OUT / "stageA" / "oof_stageA.csv", OUT / "stageA" / "info_stageA.csv"
done = done_keys(oof_path, ["model", "protocol", "seed", "fold"])

for protocol in PROTOCOLS:
    for seed in SEEDS:
        # outer 5-fold CV; PCA is refitted inside every training fold
        for fold, tr, te in splits(man, grp, protocol, seed):
            Xtr, Xte = reduce(X[tr], X[te], PCA_DIM, seed)
            for name in MODELS:
                if (name, protocol, seed, fold) in done:
                    continue
                prob, info = fit_predict(name, Xtr, y[tr], g[tr], Xte, seed, protocol == "grouped")
                # save the out-of-fold class probabilities of every test image; all results are computed from these files
                append_csv(oof_frame(name, protocol, seed, fold, te, y[te], prob), oof_path)
                append_csv(pd.DataFrame([dict(model=name, protocol=protocol, seed=seed, fold=fold, **info)]), info_path)
                acc = (prob.argmax(1) == y[te]).mean()
                print(f"{protocol:7s} seed {seed} fold {fold} {name:8s} acc {acc:.3f}", flush=True)
print("Stage A done.")
