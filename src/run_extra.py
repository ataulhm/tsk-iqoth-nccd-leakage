"""Stage E: two checks a reviewer is likely to ask for. Resumable.

  E1 class weights : TSK R=4/8/16, SVM, LogReg with balanced class weights (frozen features, pad, PCA-64),
                     naive and grouped, seeds 42-44, the same folds as Stage A.
  E2 gentler fine-tuning (grouped only, seeds 42-44, same folds):
     densenet_ft_gentle    : backbone lr 1e-5 (Stage B: 1e-4), first 3 epochs backbone frozen, patience 8, <=30 epochs
     densenet_ft_gentle_cw : the same with balanced class weights
     densenet_tsk_gentle   : DenseNet121 + TSK head with the same gentle schedule
"""
import os

import numpy as np
import pandas as pd
import torch

from common import CACHE, OUT, SEEDS, PROTOCOLS, Timer, append_csv, done_keys, load_groups, load_manifest, oof_frame
from deep import DEVICE, n_params, predict, train
from frozen import reduce, splits
from weighted import balanced_weights, fit_predict_weighted

man, grp = load_manifest(), load_groups()
y, g = man.y.to_numpy(), grp.g.to_numpy()
oof_path, info_path = OUT / "stageE" / "oof_stageE.csv", OUT / "stageE" / "info_stageE.csv"
done = done_keys(oof_path, ["model", "protocol", "seed", "fold"])

# E1: class-weighted frozen-feature models
X = np.load(CACHE / "features_pad.npy")
E1 = ["TSK-R4", "TSK-R8", "TSK-R16", "SVM", "LogReg"]
for protocol in PROTOCOLS:
    for seed in SEEDS:
        for fold, tr, te in splits(man, grp, protocol, seed):
            todo = [m for m in E1 if (m + "-cw", protocol, seed, fold) not in done]
            if not todo:
                continue
            Xtr, Xte = reduce(X[tr], X[te], 64, seed)
            for m in todo:
                prob, info = fit_predict_weighted(m, Xtr, y[tr], g[tr], Xte, seed, protocol == "grouped")
                append_csv(oof_frame(m + "-cw", protocol, seed, fold, te, y[te], prob), oof_path)
                append_csv(pd.DataFrame([dict(model=m + "-cw", protocol=protocol, seed=seed, fold=fold, n_params="",
                                              epochs_run="", best_val_loss="", predict_s="", **info)]), info_path)
                print(f"E1 {protocol:7s} s{seed} f{fold} {m + '-cw':10s} acc {(prob.argmax(1) == y[te]).mean():.3f}", flush=True)

# E2: gentler end-to-end training, grouped protocol only
imgs = torch.as_tensor(np.load(CACHE / "images_pad.npy"), device=DEVICE)
E2 = {"densenet_ft_gentle": ("densenet_ft", False), "densenet_ft_gentle_cw": ("densenet_ft", True),
      "densenet_tsk_gentle": ("densenet_tsk", False)}
for label, (arch, cw) in E2.items():
    for seed in SEEDS:
        for fold, tr, te in splits(man, grp, "grouped", seed):
            if (label, "grouped", seed, fold) in done:
                continue
            w = balanced_weights(y[tr]) if cw else None
            with Timer() as t:
                net, info = train(arch, imgs[torch.as_tensor(tr, device=DEVICE)], y[tr], g[tr], seed, epochs=int(os.environ.get("P2_E2_EPOCHS", "30")),
                                  patience=8, grouped=True, lr_body=1e-5, lr_head=1e-3, warmup=3, class_weight=w)
            with Timer() as t2:
                prob = predict(net, imgs[torch.as_tensor(te, device=DEVICE)])
            append_csv(oof_frame(label, "grouped", seed, fold, te, y[te], prob), oof_path)
            append_csv(pd.DataFrame([dict(model=label, protocol="grouped", seed=seed, fold=fold, n_params=n_params(net),
                                          epochs_run=info["epochs_run"], best_val_loss=info["best_val_loss"],
                                          predict_s=round(t2.s, 4), class_weights="" if w is None else " ".join(f"{v:.3f}" for v in w),
                                          best_epoch=info["best_epoch"], best_params="", fit_s=round(t.s, 2), n_test=len(te))]),
                       info_path)
            print(f"E2 {label:22s} s{seed} f{fold} acc {(prob.argmax(1) == y[te]).mean():.3f} best_ep {info['best_epoch']} {t.s:.0f}s", flush=True)
            del net
            torch.cuda.empty_cache()
print("Stage E done.")
