"""Stage F: published-style ANFIS on deep CNN features, under the naive and the grouped protocol. Resumable.

Fuzzy models on IQ-OTH/NCCD in the literature include VGG-19 + ANFIS, reported with very high accuracy
under slice-level splits. This stage re-runs that kind of model under both protocols, beside our TSK:

  features : frozen DenseNet121 (Stage A, padded images) and frozen VGG-19 (ImageNet weights, last conv
             block -> global average pool, 512-d), both padded 224x224
  ANFIS-D{4,6}   : the ANFIS grid partition (nf_torch.ANFISGrid): 2 Gaussian membership functions per
                   input, all 2^D rules (16 / 64), on PCA-D inputs; "-cw" = balanced class weights
  TSK-R16 / -cw  : our TSK (Stage A / E settings) on the VGG-19 features
  SVM            : tuned RBF SVM (Stage A settings) on the VGG-19 features
Each model: StandardScaler -> PCA(d) -> StandardScaler inside the training fold, the same folds and seeds
as Stages A-E, the training loop of nf_torch.py (nf_torch.fit_keras, group-aware early stopping).
"""
import functools
import types

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision

import common  # noqa: F401  (puts the src folder, with nf_torch.py, on sys.path)
import nf_torch
from common import CACHE, OUT, PRETRAINED, SEEDS, PROTOCOLS, Timer, append_csv, done_keys, load_groups, load_manifest, oof_frame, softmax, write_json
from features import to_input
from frozen import fit_predict, reduce, splits
from weighted import balanced_weights


def vgg19_features(imgs_u8, device, bs=64):
    m = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1 if PRETRAINED else None)
    m = m.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), bs):
            x = to_input(torch.as_tensor(imgs_u8[i:i + bs], device=device), device)
            out.append(F.adaptive_avg_pool2d(m.features(x), 1).flatten(1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def fit_nf(name, Xtr, ytr, gtr, Xte, seed, grouped, class_weight):
    """ANFIS-D* or TSK-R* through nf_torch.fit_keras; optional balanced class weights (as in Stage E)."""
    D = Xtr.shape[1]
    layer = nf_torch.ANFISGrid(D, 3) if name.startswith("ANFIS") else nf_torch.TSK(int(name.split("R")[1].split("-")[0]), D, 3)
    orig = nf_torch.F
    if class_weight:
        w = torch.as_tensor(balanced_weights(ytr), dtype=torch.float32, device=nf_torch.DEVICE)
        shim = types.SimpleNamespace(**{k: getattr(F, k) for k in dir(F) if not k.startswith("__")})
        shim.cross_entropy = functools.partial(F.cross_entropy, weight=w)
        nf_torch.F = shim
    try:
        with Timer() as t:
            fit = nf_torch.fit_keras(layer, Xtr, ytr, seed, groups=gtr if grouped else np.arange(len(Xtr)))
    finally:
        nf_torch.F = orig
    with Timer() as t2:
        prob = softmax(fit.predict(Xte))
    n_params = sum(p.numel() for p in fit.net.parameters())
    return prob, {"n_params": n_params, "best_epoch": fit.best_epoch, "best_params": "", "fit_s": round(t.s, 4),
                  "predict_s": round(t2.s, 4), "n_test": len(Xte)}


if __name__ == "__main__":
    man, grp = load_manifest(), load_groups()
    y, g = man.y.to_numpy(), grp.g.to_numpy()
    device = nf_torch.DEVICE
    vpath = CACHE / "features_vgg19_pad.npy"
    if not vpath.exists():
        with Timer() as t:
            np.save(vpath, vgg19_features(np.load(CACHE / "images_pad.npy"), device))
        write_json({"vgg19_extract_seconds": round(t.s, 2), "device": str(device)}, OUT / "stageF" / "vgg19_info.json")
    FEATS = {"densenet121": np.load(CACHE / "features_pad.npy"), "vgg19": np.load(vpath)}
    # (feature set, model name, PCA dims, class weights)
    JOBS = [("densenet121", "ANFIS-D4", 4, False), ("densenet121", "ANFIS-D6", 6, False), ("densenet121", "ANFIS-D6-cw", 6, True),
            ("vgg19", "ANFIS-D4", 4, False), ("vgg19", "ANFIS-D6", 6, False), ("vgg19", "ANFIS-D6-cw", 6, True),
            ("vgg19", "TSK-R16", 64, False), ("vgg19", "TSK-R16-cw", 64, True), ("vgg19", "SVM", 64, False)]
    oof_path, info_path = OUT / "stageF" / "oof_stageF.csv", OUT / "stageF" / "info_stageF.csv"
    done = done_keys(oof_path, ["model", "protocol", "seed", "fold"])
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            for fold, tr, te in splits(man, grp, protocol, seed):
                cache = {}
                for feat, name, d, cw in JOBS:
                    label = f"{feat}:{name}"
                    if (label, protocol, seed, fold) in done:
                        continue
                    if (feat, d) not in cache:
                        cache[(feat, d)] = reduce(FEATS[feat][tr], FEATS[feat][te], d, seed)
                    Xtr, Xte = cache[(feat, d)]
                    if name == "SVM":
                        prob, info = fit_predict("SVM", Xtr, y[tr], g[tr], Xte, seed, protocol == "grouped")
                    else:
                        prob, info = fit_nf(name, Xtr, y[tr], g[tr], Xte, seed, protocol == "grouped", cw)
                    append_csv(oof_frame(label, protocol, seed, fold, te, y[te], prob), oof_path)
                    append_csv(pd.DataFrame([dict(model=label, protocol=protocol, seed=seed, fold=fold, pca_dims=d, **info)]), info_path)
                    print(f"F {protocol:7s} s{seed} f{fold} {label:24s} acc {(prob.argmax(1) == y[te]).mean():.3f}", flush=True)
    print("Stage F done.")
