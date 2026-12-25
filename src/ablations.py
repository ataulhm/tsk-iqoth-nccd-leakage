"""Stage D part 1: ablations on frozen features (seeds 42-44, 5 folds). Resumable.

  pca        : PCA 16 / 32 / 128 dims (64 is Stage A)                 grouped
  rules      : TSK R = 2 / 32 (4, 8, 16 are Stage A)                   grouped
  grouping   : half and double the number of pseudo-patients          grouped
  preprocess : plain resize and centre-crop features (pad is Stage A) naive and grouped
  duplicates : naive split with exact duplicates removed              naive
  size_probe : can the features tell a non-square (wide) image from a square one?  grouped, Malignant only
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from common import CACHE, OUT, SEEDS, append_csv, done_keys, load_groups, load_manifest, oof_frame, write_json
from frozen import fit_predict, reduce, splits

man, grp = load_manifest(), load_groups()
y = man.y.to_numpy()
F = {m: np.load(CACHE / f"features_{m}.npy") for m in ["pad", "resize", "crop"]}
oof_path = OUT / "ablations" / "oof_ablations.csv"
KEY = ["ablation", "setting", "model", "protocol", "seed", "fold"]
done = done_keys(oof_path, KEY)

# (ablation, setting, features, protocol, group column, dedup, pca dim, models)
JOBS = []
for d in [16, 32, 128]:
    JOBS.append(("pca", f"d{d}", "pad", "grouped", "g", None, d, ["TSK-R8", "SVM"]))
for R in [2, 32]:
    JOBS.append(("rules", f"R{R}", "pad", "grouped", "g", None, 64, [f"TSK-R{R}"]))
for gc in ["g_half", "g_double"]:
    JOBS.append(("grouping", gc, "pad", "grouped", gc, None, 64, ["TSK-R8", "SVM", "LogReg"]))
for mode in ["resize", "crop"]:
    for p in ["naive", "grouped"]:
        JOBS.append(("preprocess", mode, mode, p, "g", None, 64, ["TSK-R8", "SVM", "LogReg"]))
JOBS.append(("duplicates", "naive_dedup", "pad", "naive", "g", True, 64, ["TSK-R8", "SVM", "LogReg"]))

for abl, setting, feat, protocol, gcol, dedup, d, models in JOBS:
    X, g = F[feat], grp[gcol].to_numpy()
    for seed in SEEDS:
        for fold, tr, te in splits(man, grp, protocol, seed, gcol=gcol, dedup=dedup):
            todo = [m for m in models if (abl, setting, m, protocol, seed, fold) not in done]
            if not todo:
                continue
            Xtr, Xte = reduce(X[tr], X[te], d, seed)
            for m in todo:
                prob, info = fit_predict(m, Xtr, y[tr], g[tr], Xte, seed, protocol == "grouped")
                append_csv(oof_frame(m, protocol, seed, fold, te, y[te], prob,
                                     {"ablation": abl, "setting": setting, "gcol": gcol}), oof_path)
                print(f"{abl:10s} {setting:11s} {protocol:7s} s{seed} f{fold} {m:7s} acc {(prob.argmax(1) == y[te]).mean():.3f}", flush=True)

# size probe: Malignant de-duplicated images, label = non-square, grouped 5-fold, LogReg on PCA-64
sel = man.index[(man.keep == 1) & (man.cls == "Malignant")].to_numpy()
ns = 1 - man.square.to_numpy()[sel]
probe = {"n_images": int(len(sel)), "n_non_square": int(ns.sum())}
for mode, X in F.items():
    aucs = []
    for seed in SEEDS:
        sc = np.zeros(len(sel))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(sel, ns, grp.g.to_numpy()[sel]):
            Xtr, Xte = reduce(X[sel[tr]], X[sel[te]], 64, seed)
            sc[te] = LogisticRegression(max_iter=5000).fit(Xtr, ns[tr]).predict_proba(Xte)[:, 1]
        aucs.append(roc_auc_score(ns, sc))
    probe[f"auc_{mode}"] = [round(a, 4) for a in aucs]
    print("size probe", mode, probe[f"auc_{mode}"], flush=True)
write_json(probe, OUT / "ablations" / "size_probe.json")
print("Ablations done.")
