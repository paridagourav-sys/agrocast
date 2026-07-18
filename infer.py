"""Pure-NumPy RandomForest inference.

The forest is exported by train/train_model.py to model/forest.npz as flat
arrays (all trees concatenated, with a per-tree offset index). Serving therefore
needs only numpy — no scikit-learn or scipy — which keeps the deployment bundle
small and cold starts fast. predict_trees() returns every tree's prediction so
the caller can take the mean (the forest prediction) and a percentile band.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "model"


@lru_cache(maxsize=1)
def _forest() -> dict[str, np.ndarray]:
    d = np.load(MODEL_DIR / "forest.npz")
    return {k: d[k] for k in d.files}


def predict_trees(x: np.ndarray) -> np.ndarray:
    """Return the per-tree predictions for one feature row `x` (shape [n_features])."""
    f = _forest()
    left, right, feat = f["left"], f["right"], f["feature"]
    thr, val, off = f["threshold"], f["value"], f["offsets"]
    n_trees = len(off) - 1
    out = np.empty(n_trees, dtype=np.float32)
    for t in range(n_trees):
        base = int(off[t])
        node = 0
        while left[base + node] != -1:              # -1 marks a leaf
            fi = feat[base + node]
            if x[fi] <= thr[base + node]:
                node = int(left[base + node])
            else:
                node = int(right[base + node])
        out[t] = val[base + node]
    return out
