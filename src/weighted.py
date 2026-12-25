"""Class-weighted versions of the Stage A classifiers (Stage E).

TSK: nf_torch.TSK and nf_torch.fit_keras from our earlier study, unchanged, with the cross-entropy given balanced class
weights (n / (3 * n_class), from the training fold) for training and early-stopping loss. This is done by
handing nf_torch a copy of torch.nn.functional whose cross_entropy carries the weights, so nf_torch.py
itself is not edited. SVM and LogReg: scikit-learn's class_weight="balanced"; SVM tuned as in Stage A.
"""
import functools
import types

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

import common  # noqa: F401  (puts the src folder, with nf_torch.py, on sys.path)
import nf_torch
from common import Timer, softmax
from frozen import _inner_cv


# class weight alpha_c = n / (3 n_c), computed on the training fold (Eq. 4)
def balanced_weights(y):
    n = np.bincount(y, minlength=3).astype(float)
    return len(y) / (3 * np.maximum(n, 1))


def fit_predict_weighted(name, Xtr, ytr, gtr, Xte, seed, grouped):
    w = balanced_weights(ytr)
    info = {"class_weights": " ".join(f"{v:.3f}" for v in w)}
    if name.startswith("TSK-R"):
        R = int(name.split("R")[1])
        shim = types.SimpleNamespace(**{k: getattr(F, k) for k in dir(F) if not k.startswith("__")})
        # swap in a weighted cross-entropy (Eq. 5) without editing nf_torch.py
        shim.cross_entropy = functools.partial(F.cross_entropy, weight=torch.as_tensor(w, dtype=torch.float32, device=nf_torch.DEVICE))
        orig, nf_torch.F = nf_torch.F, shim
        try:
            with Timer() as t:
                fit = nf_torch.fit_keras(nf_torch.TSK(R, Xtr.shape[1], 3), Xtr, ytr, seed,
                                         groups=gtr if grouped else np.arange(len(Xtr)))
        finally:
            nf_torch.F = orig
        prob = softmax(fit.predict(Xte))
        info.update(best_epoch=fit.best_epoch, best_params="")
    else:
        if name == "LogReg":
            m, kw = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced"), {}
        elif name == "SVM":
            m = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=seed, class_weight="balanced"),
                             {"C": [0.1, 1, 10, 100], "gamma": ["scale", 1e-3, 1e-2]},
                             scoring="f1_macro", cv=_inner_cv(grouped, seed), n_jobs=-1)
            kw = {"groups": gtr} if grouped else {}
        else:
            raise ValueError(name)
        with Timer() as t:
            m.fit(Xtr, ytr, **kw)
        prob = m.predict_proba(Xte)
        info.update(best_epoch="", best_params=str(getattr(m, "best_params_", "")))
    info.update(fit_s=round(t.s, 4), n_test=len(Xte))
    return prob, info
