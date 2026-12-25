"""Stage D part 2: interpretability and efficiency.

  Grad-CAM (last dense block) for densenet_ft and densenet_tsk, grouped protocol, seed 42, each fold's own test
  images; lung-field focus = share of CAM mass inside an automatic lung mask (Otsu threshold -> body = largest
  bright component with holes filled -> lungs = dark regions inside the body).
  Rule prototypes: frozen-feature TSK-R8 (PCA-64) fitted on all de-duplicated images (seed 42), and the rule
  space of each densenet_tsk fold model: per rule, the 3 images with the highest firing strength, the class its
  consequent gives at the rule centre, and its firing share by true class.
  Efficiency: parameters and inference time per 1,000 images for the two end-to-end networks.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from scipy import ndimage

import common  # noqa: F401  (puts the src folder, with nf_torch.py, on sys.path)
import nf_torch
from common import CACHE, CLASSES, OUT, Timer, ensure, load_groups, load_manifest, softmax
from deep import DEVICE, build, n_params, predict
from features import to_input
from frozen import reduce, splits

man, grp = load_manifest(), load_groups()
y, g = man.y.to_numpy(), grp.g.to_numpy()
imgs_np = np.load(CACHE / "images_pad.npy")
imgs = torch.as_tensor(imgs_np, device=DEVICE)
out = ensure(OUT / "explain")


# Otsu threshold: the grey level that best separates dark and bright pixels
def otsu(v):
    h, _ = np.histogram(v, 256, (0, 256))
    p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return int(np.argmax(sb))


# Automatic lung mask: body = largest bright region with holes filled; lungs = dark regions inside the body.
# Small dark specks (< 1% of the image) are dropped.
def lung_mask(u8):
    gray = u8.mean(2)
    bright = gray > otsu(gray)
    lab, n = ndimage.label(bright)
    if n == 0:
        return np.zeros_like(bright)
    body = lab == (np.argmax(ndimage.sum(bright, lab, range(1, n + 1))) + 1)
    body = ndimage.binary_fill_holes(body)
    lungs = body & ~bright
    lab, n = ndimage.label(lungs)
    if n:
        sizes = ndimage.sum(lungs, lab, range(1, n + 1))
        lungs = np.isin(lab, 1 + np.where(sizes >= 0.01 * lungs.size)[0])
    return lungs


# Grad-CAM: weight each feature map of the last dense block by the mean gradient of the predicted class,
# sum, keep the positive part, upsample to the image and scale to 0-1.
def gradcam(net, x):
    net.eval()
    A = net.features(x).float()
    A.retain_grad()
    logits = net.classify(Fn.adaptive_avg_pool2d(Fn.relu(A), 1).flatten(1))
    pred = logits.argmax(1)
    logits.gather(1, pred[:, None]).sum().backward()
    w = A.grad.mean((2, 3), keepdim=True)
    cam = Fn.relu((w * A).sum(1, keepdim=True))
    cam = Fn.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.flatten(1).max(1).values[:, None, None] + 1e-8)
    return cam.detach().cpu().numpy(), softmax(logits.detach().cpu().numpy())


masks = {}
rows, cams_small = [], {}
for name in ["densenet_ft", "densenet_tsk"]:
    for fold, tr, te in splits(man, grp, "grouped", 42):
        net = build(name).to(DEVICE)
        net.load_state_dict(torch.load(CACHE / "models" / f"{name}_grouped_s42_f{fold}.pt", map_location=DEVICE))
        for i in range(0, len(te), 16):
            b = te[i:i + 16]
            cam, prob = gradcam(net, to_input(imgs[torch.as_tensor(b, device=DEVICE)], DEVICE))
            for j, k in enumerate(b):
                if k not in masks:
                    masks[k] = lung_mask(imgs_np[k])
                m = masks[k]
                rows.append(dict(model=name, fold=fold, idx=int(k), y=int(y[k]), pred=int(prob[j].argmax()),
                                 # focus = share of the Grad-CAM mass inside the lung mask (reported in Section 6.6)
                                 focus=float((cam[j] * m).sum() / (cam[j].sum() + 1e-8)), lung_frac=float(m.mean()),
                                 square=int(man.square[k])))
                cams_small[(name, int(k))] = Fn.avg_pool2d(torch.as_tensor(cam[j])[None, None], 4)[0, 0].numpy().astype(np.float16)
        del net; torch.cuda.empty_cache()
    print("Grad-CAM done:", name, flush=True)
pd.DataFrame(rows).to_csv(out / "gradcam_scores.csv", index=False)
keys = sorted(cams_small)
np.savez_compressed(out / "gradcam_maps_56.npz", model=np.array([k[0] for k in keys]), idx=np.array([k[1] for k in keys]),
                    cam=np.stack([cams_small[k] for k in keys]))
mk = sorted(masks)
np.savez_compressed(out / "lung_masks_224.npz", idx=np.array(mk), mask=np.stack([masks[k] for k in mk]).astype(np.uint8))

# rule prototypes
proto = []
def rules_table(source, firing, centres_logits, idx):
    for r in range(firing.shape[1]):
        top = idx[np.argsort(-firing[:, r])[:3]]
        share = {f"share_{c}": float(firing[y[idx] == k, r].sum() / firing[:, r].sum()) for k, c in enumerate(CLASSES)}
        proto.append(dict(source=source, rule=r, class_at_centre=CLASSES[int(centres_logits[r].argmax())],
                          top1=int(top[0]), top2=int(top[1]), top3=int(top[2]),
                          mean_firing=float(firing[:, r].mean()), **share))

keep = man.index[man.keep == 1].to_numpy()
X = np.load(CACHE / "features_pad.npy")
Z, _ = reduce(X[keep], X[keep][:1], 64, 42)
fit = nf_torch.fit_keras(nf_torch.TSK(8, Z.shape[1], 3), Z, y[keep], 42, groups=g[keep])
tsk = fit.layers[-1]
c, W, b = tsk.c.numpy(), tsk.W.numpy(), tsk.b.numpy()
rules_table("frozen_TSK-R8_all", tsk.firing(Z).numpy(), np.einsum("rd,rdc->rc", c, W) + b, keep)
for fold, tr, te in splits(man, grp, "grouped", 42):
    net = build("densenet_tsk").to(DEVICE)
    net.load_state_dict(torch.load(CACHE / "models" / f"densenet_tsk_grouped_s42_f{fold}.pt", map_location=DEVICE))
    net.eval()
    with torch.no_grad():
        zs = [net.to_rule_space(net.embed(to_input(imgs[torch.as_tensor(keep[i:i + 64], device=DEVICE)], DEVICE)).float())
              for i in range(0, len(keep), 64)]
        z = torch.cat(zs)
        fire = net.tsk._firing(z).cpu().numpy()
        cc, WW, bb = net.tsk.p_c.detach().cpu().numpy(), net.tsk.p_W.detach().cpu().numpy(), net.tsk.p_b.detach().cpu().numpy()
    rules_table(f"densenet_tsk_f{fold}", fire, np.einsum("rd,rdc->rc", cc, WW) + bb, keep)
    del net; torch.cuda.empty_cache()
pd.DataFrame(proto).to_csv(out / "rule_prototypes.csv", index=False)

# efficiency of the end-to-end networks (inference on all de-duplicated images, batch 64, best of 3)
eff = []
for name in ["densenet_ft", "densenet_tsk"]:
    net = build(name).to(DEVICE)
    x = imgs[torch.as_tensor(keep, device=DEVICE)]
    predict(net, x[:64])
    ts = []
    for _ in range(3):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        with Timer() as t:
            predict(net, x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        ts.append(t.s)
    eff.append(dict(model=name, n_params=n_params(net), ms_per_1k_images=round(min(ts) / len(keep) * 1e6, 1)))
    del net; torch.cuda.empty_cache()
pd.DataFrame(eff).to_csv(out / "efficiency_deep.csv", index=False)
print(pd.DataFrame(eff))
print("Explain done.")
