"""Cross-validation of classifiers on frozen DenseNet121 features (used by Stage A and the ablations).

Inside every training fold: StandardScaler -> PCA(d, random_state=seed) -> StandardScaler, fitted on the
training images only. TSK is the TSK model and training loop from our earlier study (nf_torch.TSK, nf_torch.fit_keras with
group-aware early stopping). SVM and RF are tuned by an inner 3-fold CV that respects groups in the grouped
protocol (macro-F1).
"""
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import common  # noqa: F401  (puts the src folder, with nf_torch.py, on sys.path)
import nf_torch
from common import N_FOLDS, Timer, softmax

warnings.filterwarnings("ignore", message="The `probability` parameter was deprecated")


# The two evaluation protocols of the paper (Section 5.1):
#   naive  : all 1,097 images, StratifiedKFold (how most published studies split this dataset)
#   grouped: de-duplicated images, StratifiedGroupKFold on pseudo-patients (no patient on both sides)
def splits(man, groups, protocol, seed, gcol="g", dedup=None):
    """(fold, train idx, test idx). naive: StratifiedKFold; grouped: StratifiedGroupKFold on groups[gcol].
    dedup (default: True for grouped, False for naive) chooses one copy per exact duplicate."""
    if dedup is None:
        dedup = protocol == "grouped"
    idx = man.index[man.keep == 1].to_numpy() if dedup else man.index.to_numpy()
    y = man.y.to_numpy()[idx]
    if protocol == "naive":
        it = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(idx, y)
    else:
        g = groups[gcol].to_numpy()[idx]
        it = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed).split(idx, y, g)
    return [(f, idx[tr], idx[te]) for f, (tr, te) in enumerate(it)]


# scale -> PCA -> scale, fitted on the training fold only, then applied to the test fold (no leakage)
def reduce(Xtr, Xte, d, seed):
    d = min(d, len(Xtr) - 1)   # only binds in tiny smoke tests
    pre = make_pipeline(StandardScaler(), PCA(n_components=d, random_state=seed), StandardScaler())
    return pre.fit_transform(Xtr).astype(np.float32), pre.transform(Xte).astype(np.float32)


def _inner_cv(grouped, seed):
    return (StratifiedGroupKFold(3, shuffle=True, random_state=seed) if grouped
            else StratifiedKFold(3, shuffle=True, random_state=seed))


def fit_predict(name, Xtr, ytr, gtr, Xte, seed, grouped):
    """Returns (probabilities, info dict with fit/predict seconds, n_params, chosen hyperparameters)."""
    info = {}
    D, C = Xtr.shape[1], 3
    if name.startswith("TSK-R"):
        R = int(name.split("R")[1])
        # groups for the early-stopping split: pseudo-patients (grouped) or one group per image (naive)
        es_groups = gtr if grouped else np.arange(len(Xtr))   # naive: random 15% validation, as in our earlier study
        with Timer() as t:
            fit = nf_torch.fit_keras(nf_torch.TSK(R, D, C), Xtr, ytr, seed, groups=es_groups)
        with Timer() as t2:
            prob = softmax(fit.predict(Xte))
        # parameter count P = 2RD + RDC + RC = 5,168 for R = 16, D = 64, C = 3
        info.update(n_params=R * D * 2 + R * D * C + R * C, best_epoch=fit.best_epoch)
    else:
        fit_kw = {}
        if name == "LogReg":
            m = LogisticRegression(C=1.0, max_iter=5000)
        elif name == "MLP":
            m = MLPClassifier((128,), alpha=1e-3, early_stopping=True, max_iter=1000, random_state=seed)
        elif name == "SVM":
            # RBF SVM tuned by inner 3-fold CV on macro-F1; the inner folds respect groups in the grouped protocol
            m = GridSearchCV(SVC(kernel="rbf", probability=True, random_state=seed),
                             {"C": [0.1, 1, 10, 100], "gamma": ["scale", 1e-3, 1e-2]},
                             scoring="f1_macro", cv=_inner_cv(grouped, seed), n_jobs=-1)
            fit_kw = {"groups": gtr} if grouped else {}
        elif name == "RF":
            m = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
                             {"max_depth": [None, 10], "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.3]},
                             scoring="f1_macro", cv=_inner_cv(grouped, seed), n_jobs=1)
            fit_kw = {"groups": gtr} if grouped else {}
        else:
            raise ValueError(name)
        with Timer() as t:
            m.fit(Xtr, ytr, **fit_kw)
        with Timer() as t2:
            prob = m.predict_proba(Xte)
        est = m.best_estimator_ if hasattr(m, "best_estimator_") else m
        if hasattr(m, "best_params_"):
            info["best_params"] = str(m.best_params_)
        if name == "LogReg":
            info["n_params"] = est.coef_.size + est.intercept_.size
        elif name == "MLP":
            info["n_params"] = sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_)
        elif name == "SVM":
            info["n_params"] = est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size
        elif name == "RF":
            info["n_params"] = int(sum(t.tree_.node_count for t in est.estimators_))   # tree nodes
    info.update(fit_s=round(t.s, 4), predict_s=round(t2.s, 4), n_test=len(Xte))
    cols = ["n_params", "best_epoch", "best_params", "fit_s", "predict_s", "n_test"]   # fixed CSV columns
    return prob, {k: info.get(k, "") for k in cols}
