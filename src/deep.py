"""Networks trained end to end on the padded 224x224 images (Stages B and C)."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms.v2.functional as TF
from sklearn.model_selection import GroupShuffleSplit

import common  # noqa: F401  (puts the src folder, with nf_torch.py, on sys.path)
import nf_torch
from common import EPOCHS, PRETRAINED
from features import to_input

DEVICE = nf_torch.DEVICE


class DenseNetFT(nn.Module):
    """DenseNet121 (ImageNet weights), every layer fine-tuned, linear 3-class head."""
    def __init__(self):
        super().__init__()
        m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if PRETRAINED else None)
        self.features = m.features
        self.head = nn.Linear(1024, 3)

    def embed(self, x):
        return F.adaptive_avg_pool2d(F.relu(self.features(x)), 1).flatten(1)

    def classify(self, z):
        return self.head(z)

    def forward(self, x):
        z = self.embed(x)
        with torch.autocast("cuda", enabled=False):
            return self.classify(z.float())

    def head_params(self):
        return list(self.head.parameters())


class DenseNetTSK(DenseNetFT):
    """DenseNet121 backbone -> Linear 1024->64 -> BatchNorm (no affine) -> the TSK (R rules), trained jointly."""
    def __init__(self, R=8, D=64):
        super().__init__()
        del self.head
        self.proj = nn.Linear(1024, D)
        self.bn = nn.BatchNorm1d(D, affine=False)
        self.tsk = nf_torch.TSK(R, D, 3)

    def to_rule_space(self, z):
        return self.bn(self.proj(z))

    def classify(self, z):
        return self.tsk(self.to_rule_space(z))

    def head_params(self):
        return list(self.proj.parameters()) + list(self.tsk.parameters())


def build(name):
    return {"densenet_ft": DenseNetFT, "densenet_tsk": DenseNetTSK}[name]()


def augment(xb, gen):
    """Mild augmentation, per image: horizontal flip (p=0.5), rotation +-10 deg, scale 0.9-1.1."""
    out = []
    r = torch.rand(len(xb), 3, generator=gen)
    for i in range(len(xb)):
        x = xb[i]
        if r[i, 0] < 0.5:
            x = TF.horizontal_flip(x)
        x = TF.affine(x, angle=float(r[i, 1] * 20 - 10), translate=[0, 0], scale=float(0.9 + 0.2 * r[i, 2]), shear=[0.0])
        out.append(x)
    return torch.stack(out)


@torch.no_grad()
def predict(net, imgs_u8, bs=64):
    net.eval()
    out = []
    for i in range(0, len(imgs_u8), bs):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            out.append(net(to_input(imgs_u8[i:i + bs], DEVICE)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def train(name, imgs_tr, ytr, gtr, seed, epochs=EPOCHS, bs=16, patience=6, grouped=True,
          lr_body=1e-4, lr_head=1e-3, warmup=0, class_weight=None):
    """imgs_tr: uint8 tensor on the device (N,224,224,3). Early stopping on val loss of a 15% inner split
    (GroupShuffleSplit on groups when grouped, otherwise a random split), best weights restored.
    Stage E options (defaults reproduce Stages B and C exactly): lr_body / lr_head; warmup = number of first
    epochs with the backbone frozen (its learning rate 0; patience counts only after them); class_weight =
    per-class weights for the training and validation loss."""
    nf_torch._seed_all(seed)
    net = build(name).to(DEVICE)
    split_groups = gtr if grouped else np.arange(len(ytr))
    fi, vi = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(ytr, ytr, split_groups))
    yt = torch.as_tensor(ytr, device=DEVICE)
    head = set(id(p) for p in net.head_params())
    body = [p for p in net.parameters() if id(p) not in head]
    opt = torch.optim.AdamW([{"params": body, "lr": lr_body}, {"params": net.head_params(), "lr": lr_head}], weight_decay=1e-4)
    cw = None if class_weight is None else torch.as_tensor(class_weight, dtype=torch.float32, device=DEVICE)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_ep, wait, ep_run = math.inf, None, 0, 0, 0
    for ep in range(epochs):
        opt.param_groups[0]["lr"] = 0.0 if ep < warmup else lr_body
        net.train()
        perm = torch.as_tensor(fi)[torch.randperm(len(fi), generator=gen)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs].to(DEVICE)
            if len(b) < 2:
                continue
            x = augment(to_input(imgs_tr[b], DEVICE), gen)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = F.cross_entropy(net(x), yt[b], weight=cw)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        ep_run = ep + 1
        pv = predict(net, imgs_tr[torch.as_tensor(vi, device=DEVICE)])
        vl = float(F.nll_loss(torch.log(torch.as_tensor(pv).clamp_min(1e-8)), torch.as_tensor(ytr[vi]),
                              weight=None if cw is None else cw.cpu()))
        if vl < best:
            best, best_ep, wait = vl, ep + 1, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        elif ep >= warmup:
            wait += 1
            if wait >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"best_epoch": best_ep, "epochs_run": ep_run, "best_val_loss": round(best, 5)}


def n_params(net):
    return sum(p.numel() for p in net.parameters())
