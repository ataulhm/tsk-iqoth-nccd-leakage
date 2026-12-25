"""Shared settings and helpers for the Paper 2 (IQ-OTH/NCCD CT) experiments.

Paths are relative to the repository root; data are read from data/IQ-OTH_NCCD and never changed.
The TSK model and its training loop (src/nf_torch.py) are copied unchanged from our earlier study on clinical data.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]                 # repository root
DATA = Path(os.environ.get("P2_DATA", ROOT / "data" / "IQ-OTH_NCCD"))   # see data/README.md
OUT = Path(os.environ.get("P2_OUT", ROOT / "results"))
CACHE = ROOT / "cache"                                     # images and features (not results)
PAPER1_SRC = ROOT / "src"                                  # nf_torch.py lives here
sys.path.insert(0, str(PAPER1_SRC))

CLASSES = ["Normal", "Benign", "Malignant"]                # label 0, 1, 2
FOLDER_TO_CLASS = {"Normal cases": "Normal", "Bengin cases": "Benign", "Benign cases": "Benign",
                   "Malignant cases": "Malignant"}
SEEDS = [42, 43, 44]
N_FOLDS = 5
# number of pseudo-patients per class, taken from the 110 cases stated in the dataset description
K_GROUPS = {"Normal": 55, "Benign": 15, "Malignant": 40}   # cases stated in the dataset README (110)
PROTOCOLS = ["naive", "grouped"]
PRETRAINED = os.environ.get("P2_NO_PRETRAINED", "") == ""   # smoke tests only
EPOCHS = int(os.environ.get("P2_EPOCHS", "25"))
if os.environ.get("P2_SMOKE"):                              # tiny synthetic run to test the code, never for results
    K_GROUPS = {"Normal": 6, "Benign": 3, "Malignant": 5}
    SEEDS = [42]


def ensure(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)


def load_manifest():
    return pd.read_csv(OUT / "audit" / "manifest.csv")


def load_groups():
    return pd.read_csv(OUT / "audit" / "groups.csv")


def load_folds():
    return pd.read_csv(OUT / "audit" / "folds.csv")


# which images a protocol uses: all 1,097 (naive) or the 1,054 kept after removing exact duplicates (grouped)
def protocol_index(man, protocol):
    """Images used by a protocol: naive = all 1,097 (as published papers do); grouped = one copy per duplicate."""
    if protocol == "naive":
        return man.index.to_numpy()
    return man.index[man["keep"] == 1].to_numpy()


def append_csv(df, path):
    path = Path(path)
    ensure(path.parent)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path, cols):
    path = Path(path)
    if not path.exists():
        return set()
    d = pd.read_csv(path, usecols=cols).drop_duplicates()
    return set(map(tuple, d[cols].itertuples(index=False, name=None)))


def oof_frame(model, protocol, seed, fold, idx, y, prob, extra=None):
    df = pd.DataFrame({"model": model, "protocol": protocol, "seed": seed, "fold": fold,
                       "idx": idx, "y": y, "p0": prob[:, 0], "p1": prob[:, 1], "p2": prob[:, 2]})
    for k, v in (extra or {}).items():
        df[k] = v
    return df


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def write_json(obj, path):
    ensure(Path(path).parent)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


class Timer:
    def __enter__(self):
        self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t
