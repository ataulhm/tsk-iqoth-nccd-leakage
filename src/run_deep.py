"""Stage B (densenet_ft) and Stage C (densenet_tsk): end-to-end training, naive vs grouped CV, same folds as Stage A.
Usage: python run_deep.py densenet_ft | densenet_tsk      Resumable per (protocol, seed, fold)."""
import sys

import numpy as np
import pandas as pd
import torch

from common import CACHE, OUT, SEEDS, PROTOCOLS, Timer, append_csv, done_keys, ensure, load_groups, load_manifest, oof_frame
from deep import DEVICE, n_params, predict, train
from frozen import splits

name = sys.argv[1]
stage = {"densenet_ft": "stageB", "densenet_tsk": "stageC"}[name]
man, grp = load_manifest(), load_groups()
imgs = torch.as_tensor(np.load(CACHE / "images_pad.npy"), device=DEVICE)
y, g = man.y.to_numpy(), grp.g.to_numpy()
oof_path, info_path = OUT / stage / f"oof_{stage}.csv", OUT / stage / f"info_{stage}.csv"
models_dir = ensure(CACHE / "models")
done = done_keys(oof_path, ["protocol", "seed", "fold"])

for protocol in PROTOCOLS:
    for seed in SEEDS:
        for fold, tr, te in splits(man, grp, protocol, seed):
            if (protocol, seed, fold) in done:
                continue
            with Timer() as t:
                net, info = train(name, imgs[torch.as_tensor(tr, device=DEVICE)], y[tr], g[tr], seed,
                                  grouped=protocol == "grouped")
            te_t = imgs[torch.as_tensor(te, device=DEVICE)]
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            with Timer() as t2:
                prob = predict(net, te_t)
            append_csv(oof_frame(name, protocol, seed, fold, te, y[te], prob), oof_path)
            append_csv(pd.DataFrame([dict(model=name, protocol=protocol, seed=seed, fold=fold, fit_s=round(t.s, 2),
                                          predict_s=round(t2.s, 4), n_test=len(te), n_params=n_params(net), **info)]),
                       info_path)
            if protocol == "grouped" and seed == 42:
                torch.save(net.state_dict(), models_dir / f"{name}_grouped_s42_f{fold}.pt")
            acc = (prob.argmax(1) == y[te]).mean()
            print(f"{name} {protocol:7s} seed {seed} fold {fold} acc {acc:.3f} best_ep {info['best_epoch']} {t.s:.0f}s", flush=True)
            del net
            torch.cuda.empty_cache()
print(f"{stage} done.")
