"""Step 3: pseudo-patient groups and the fold assignments shared by every stage.

The dataset has no patient IDs, but its README states 110 cases (Normal 55, Benign 15, Malignant 40).
Within each class, the de-duplicated images are clustered (Ward linkage on L2-normalised frozen
DenseNet121 features of the padded images) into that many groups. A removed duplicate gets the group of
its kept copy. Half and double the number of groups are made for the robustness ablation.

folds.csv: for each protocol (naive: all images, StratifiedKFold; grouped: de-duplicated images,
StratifiedGroupKFold on the main groups) and seed (42, 43, 44), the test fold of each image.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import normalize

from common import CACHE, OUT, CLASSES, K_GROUPS, SEEDS, N_FOLDS, load_manifest, protocol_index, write_json

man = load_manifest()
# frozen DenseNet121 features of the padded images, L2-normalised so that Ward clustering compares directions
feats = normalize(np.load(CACHE / "features_pad.npy"))
# keep = first copy of each exact duplicate; md5_to_idx maps a duplicate to its kept copy
keep = man.keep.to_numpy() == 1
md5_to_idx = {m: i for i, m in zip(man.index[keep], man.md5[keep])}

out = pd.DataFrame({"idx": man.index, "cls": man.cls, "y": man.y})
summary = {}
# three groupings: the main one (110 groups) and half / double for the sensitivity check
for name, mult in [("g", 1.0), ("g_half", 0.5), ("g_double", 2.0)]:
    gid = np.full(len(man), -1)
    offset = 0
    for c in CLASSES:
        sel = np.where(keep & (man.cls.to_numpy() == c))[0]
        k = max(2, int(round(K_GROUPS[c] * mult)))
        # cluster this class into k pseudo-patients; group ids are made unique across classes with offset
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(feats[sel])
        gid[sel] = lab + offset
        offset += k
    # a removed duplicate joins the group of its kept copy
    for i in np.where(~keep)[0]:
        gid[i] = gid[md5_to_idx[man.md5[i]]]
    assert (gid >= 0).all()
    out[name] = gid
    sizes = out[keep].groupby(name).size()
    summary[name] = {"n_groups": int(out[name].nunique()),
                     "groups_per_class": out.groupby("cls")[name].nunique().to_dict(),
                     "images_per_group_min_median_max": [int(sizes.min()), float(sizes.median()), int(sizes.max())]}
out.to_csv(OUT / "audit" / "groups.csv", index=False)

rows = []
# folds for both protocols and all three seeds; every stage reads them from folds.csv
for seed in SEEDS:
    idx = protocol_index(man, "naive")
    for f, (_, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(idx, man.y[idx])):
        rows += [("naive", seed, int(i), f) for i in idx[te]]
    idx = protocol_index(man, "grouped")
    # grouped protocol: no pseudo-patient appears in both training and test folds
    sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(sgkf.split(idx, man.y[idx], out.g[idx])):
        rows += [("grouped", seed, int(i), f) for i in idx[te]]
folds = pd.DataFrame(rows, columns=["protocol", "seed", "idx", "fold"])
folds.to_csv(OUT / "audit" / "folds.csv", index=False)

# checks: every image once per protocol x seed; no group on both sides in the grouped protocol
chk = {}
for (p, s), d in folds.groupby(["protocol", "seed"]):
    chk[f"{p}_{s}_n"] = len(d)
    chk[f"{p}_{s}_unique"] = int(d.idx.nunique())
    g = out.g.to_numpy()[d.idx.to_numpy()]
    # must be 0 for the grouped protocol: a group split across folds would be leakage
    chk[f"{p}_{s}_groups_split_across_folds"] = int((pd.Series(d.fold.to_numpy()).groupby(g).nunique() > 1).sum())
    chk[f"{p}_{s}_test_per_class_per_fold"] = d.assign(c=man.cls[d.idx].to_numpy()).groupby(["fold", "c"]).size().unstack().to_dict()
summary["fold_checks"] = chk
write_json(summary, OUT / "audit" / "groups_summary.json")
print({k: v for k, v in summary.items() if k != "fold_checks"})
print("grouped protocol: groups split across folds =",
      [chk[f"grouped_{s}_groups_split_across_folds"] for s in SEEDS])
