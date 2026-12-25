"""PyTorch TSK fuzzy classifier and its training loop, shared with our earlier study on clinical data.

The model and training code are unchanged from that study; only comments were added here.
  * First-order TSK: Gaussian memberships, normalised firing strengths, linear consequents (Eqs. 1-3).
  * ANFISGrid: grid-partition ANFIS, used only for the comparison in Stage F.
  * fit_keras: Adam (lr 0.01, eps 1e-7), cross-entropy on logits, batch 32, rows shuffled every epoch,
    early stopping on validation loss with patience 15 and the best weights restored (Keras-like behaviour,
    hence the function name).
Device: NF_DEVICE (default "cuda" when a GPU is visible, else "cpu").
"""
import itertools
import math
import os

# deterministic cuBLAS kernels on the GPU; must be set before CUDA starts
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit

# Run on the GPU when one is visible; deterministic algorithms make runs repeatable for a given seed.
DEVICE = torch.device(os.environ.get("NF_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)


class _Arr:
    """Gives a torch parameter the .numpy() method that the Keras code calls on weights."""
    def __init__(self, t):
        self.t = t
    def numpy(self):
        return self.t.detach().cpu().numpy()


class _KerasLike(nn.Module):
    """Expose weights as .c / .s / .W / .b with .numpy(), as the TF layers do."""
    def __getattr__(self, name):
        if name in ("c", "s", "W", "b", "m"):
            return _Arr(nn.Module.__getattr__(self, "p_" + name))
        return nn.Module.__getattr__(self, name)


# ---------------------------------------------------------------------------
# First-order TSK fuzzy classifier (Eqs. 1-3 of the paper).
#   R rules, D inputs (PCA features), C classes.
#   Rule r: centre c_r (D values), width sigma_r (D values), linear consequent W_r x + b_r per class.
# ---------------------------------------------------------------------------
class TSK(_KerasLike):
    """First-order TSK: Gaussian MFs, normalised firing (softmax of -distance), linear consequents."""
    def __init__(self, R, D, C):
        super().__init__()
        self.R, self.D, self.C = R, D, C
        # rule centres c_rd, small random start
        self.p_c = nn.Parameter(torch.randn(R, D) * 0.05)
        # raw width parameters s_rd; the width is softplus(s_rd) + 1e-6, always positive
        self.p_s = nn.Parameter(torch.ones(R, D))
        # consequent weights W_r: one D x C linear model per rule
        self.p_W = nn.Parameter(torch.randn(R, D, C) * 0.05)
        # consequent biases b_r
        self.p_b = nn.Parameter(torch.zeros(R, C))

    def _firing(self, x):
        sig = F.softplus(self.p_s) + 1e-6
        # squared distance of each sample to each rule centre, scaled by the widths: shape (batch, R)
        dist = ((x.unsqueeze(1) - self.p_c) ** 2 / (2 * sig ** 2)).sum(-1)
        # softmax of -distance = product of Gaussian memberships, normalised over rules (Eq. 1)
        return torch.softmax(-dist, -1)

    def firing(self, x):
        """Firing strengths for a numpy array, returned with .numpy() like the TF layer."""
        with torch.no_grad():
            return _Arr(self._firing(torch.as_tensor(np.asarray(x, np.float32), device=self.p_c.device)))

    def forward(self, x):
        w = self._firing(x)
        # each rule's linear model W_r x + b_r gives one score per class: shape (batch, R, C)
        lin = torch.einsum("bd,rdc->brc", x, self.p_W) + self.p_b
        # class scores f(x) = sum over rules of firing strength x rule output (Eq. 2); softmax is applied later (Eq. 3)
        return (w.unsqueeze(-1) * lin).sum(1)


class ANFISGrid(_KerasLike):
    """Classic ANFIS-style grid partition: 2 shared Gaussian MFs per input, all 2^D rules (D small)."""
    def __init__(self, D, C):
        super().__init__()
        self.D, self.C = D, C
        idx = torch.tensor(list(itertools.product([0, 1], repeat=D)), dtype=torch.long)  # (R, D)
        self.register_buffer("idx", idx)
        self.R = len(idx)
        self.p_m = nn.Parameter(torch.tensor([[-1.0, 1.0]] * D))
        self.p_s = nn.Parameter(torch.ones(D, 2))
        self.p_W = nn.Parameter(torch.randn(self.R, D, C) * 0.05)
        self.p_b = nn.Parameter(torch.zeros(self.R, C))

    def forward(self, x):
        sig = F.softplus(self.p_s) + 1e-6
        d = torch.arange(self.D, device=x.device)
        cr = self.p_m[d, self.idx]   # (R, D)
        sr = sig[d, self.idx]
        dist = ((x.unsqueeze(1) - cr) ** 2 / (2 * sr ** 2)).sum(-1)
        w = torch.softmax(-dist, -1)
        lin = torch.einsum("bd,rdc->brc", x, self.p_W) + self.p_b
        return (w.unsqueeze(-1) * lin).sum(1)


class Fitted:
    """What fit_keras returns: .predict(X) gives logits, .layers[-1] is the fuzzy layer, .best_epoch."""
    def __init__(self, net, best_epoch):
        self.net, self.best_epoch = net, best_epoch
        self.layers = [net]

    def predict(self, X, verbose=0, batch_size=4096):
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                xb = torch.as_tensor(np.asarray(X[i:i + batch_size], np.float32), device=DEVICE)
                out.append(self.net(xb).cpu())
        return torch.cat(out).numpy()


def _seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


# ---------------------------------------------------------------------------
# Training loop used for every TSK model in the paper.
# Adam (lr 0.01), batch 32, at most 150 epochs, early stopping on a 15% validation part (patience 15).
# In the grouped protocol the validation part is split by pseudo-patient, so it never shares a patient
# with the data the model is fitted on.
# ---------------------------------------------------------------------------
def fit_keras(layer, Xtr, ytr, seed, epochs=150, groups=None, early_stopping=True):
    """Same contract as the TF fit_keras.

    groups=None : validation = last 15% of rows (Keras validation_split; used on unique records only).
    groups given: GroupShuffleSplit, so all records of one group sit on one side (np.arange(n) = random split).
    early_stopping=False : no validation part, train on all rows for `epochs` epochs.
    """
    # build the layer under the seed, as Keras does after set_random_seed
    _seed_all(seed)
    net = type(layer)(*_ctor_args(layer)).to(DEVICE)
    Xtr = np.asarray(Xtr, np.float32); ytr = np.asarray(ytr, np.int64)

    if not early_stopping:
        fit_i, val_i = np.arange(len(Xtr)), None
    elif groups is None:
        split_at = int(math.floor(len(Xtr) * 0.85))
        fit_i, val_i = np.arange(split_at), np.arange(split_at, len(Xtr))
    else:
        # group-aware validation split: all images of one group fall on the same side
        fit_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(Xtr, ytr, groups))

    xf = torch.as_tensor(Xtr[fit_i], device=DEVICE); yf = torch.as_tensor(ytr[fit_i], device=DEVICE)
    if val_i is not None:
        xv = torch.as_tensor(Xtr[val_i], device=DEVICE); yv = torch.as_tensor(ytr[val_i], device=DEVICE)

    opt = torch.optim.Adam(net.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-7)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = len(xf)
    best, best_state, best_epoch, wait = math.inf, None, epochs, 0

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=gen).to(DEVICE)
        for i in range(0, n, 32):
            b = perm[i:i + 32]
            opt.zero_grad(set_to_none=True)
            # cross-entropy on the class scores; class-weighted runs swap in a weighted version (weighted.py)
            loss = F.cross_entropy(net(xf[b]), yf[b])
            loss.backward()
            opt.step()
        if val_i is None:
            continue
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(xv), yv).item()
        if best_state is None:   # Keras keeps the first epoch's weights as the starting "best"
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}; best_epoch = ep + 1
        wait += 1
        # keep the weights of the epoch with the lowest validation loss
        if vl < best:
            best, wait, best_epoch = vl, 0, ep + 1
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            continue
        # stop after 15 epochs without improvement
        if wait >= 15 and ep > 0:
            break

    if best_state is not None:   # Keras 3 restores the best weights at the end of training
        net.load_state_dict(best_state)
    net.eval()
    return Fitted(net, best_epoch)


def _ctor_args(layer):
    if isinstance(layer, TSK):
        return (layer.R, layer.D, layer.C)
    if isinstance(layer, ANFISGrid):
        return (layer.D, layer.C)
    raise TypeError(type(layer))
