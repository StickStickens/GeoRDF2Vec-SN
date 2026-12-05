"""Late fusion: one logistic regression per feature block, combined by a meta logistic regression on their
out-of-fold class probabilities. Validation and test protocols are the same as research.common.

Base C per block is tuned on the out-of-fold predictions inside the training part only.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from research.common import labels, scores

BASE_GRID = [0.01, 0.1, 1, 10, 100]


def _oof(X, y, tr, C, folds):
    """Out-of-fold probabilities on tr for one C."""
    P = np.zeros((len(tr), len(np.unique(y[tr]))))
    for a, b in folds:
        m = LogisticRegression(C=C, max_iter=3000).fit(X[tr[a]], y[tr[a]])
        P[b] = m.predict_proba(X[tr[b]])
    return P


def fit_predict(blocks: dict, y: np.ndarray, tr: np.ndarray, te: np.ndarray, seed: int = 0, meta_C: float = 1.0,
                return_detail: bool = False):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y[tr]))
    oof, test_p, chosen = [], [], {}
    for name, X in blocks.items():
        best = None
        for C in BASE_GRID:
            P = _oof(X, y, tr, C, folds)
            f = f1_score(y[tr], np.unique(y[tr])[P.argmax(1)], average="macro")
            if best is None or f > best[0]:
                best = (f, C, P)
        chosen[name] = (best[1], round(best[0], 3))
        oof.append(best[2])
        test_p.append(LogisticRegression(C=best[1], max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te]))
    Z = np.log(np.clip(np.hstack(oof), 1e-6, 1))
    Zt = np.log(np.clip(np.hstack(test_p), 1e-6, 1))
    meta = LogisticRegression(C=meta_C, max_iter=3000).fit(Z, y[tr])
    pred = meta.predict(Zt)
    return (pred, chosen) if return_detail else pred


def validate(dataset: str, blocks: dict, seed: int = 0, repeats: int = 3) -> dict:
    lab = labels(dataset)
    y, split = lab["class"].to_numpy(), lab["split"].to_numpy()
    blocks = {k: (v.tocsr() if sp.issparse(v) else v) for k, v in blocks.items()}
    if dataset == "dmg777k":
        tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "valid")
        pred, chosen = fit_predict(blocks, y, tr, va, seed, return_detail=True)
        return {**scores(y[va], pred), "base": str(chosen)}
    use = np.flatnonzero(split != "test")
    rows = []
    for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(use, y[use]):
        rows.append(scores(y[use[b]], fit_predict(blocks, y, use[a], use[b], seed)))
    return pd.DataFrame(rows).mean().to_dict()


def test(dataset: str, blocks: dict, seed: int = 0) -> dict:
    lab = labels(dataset)
    y, split = lab["class"].to_numpy(), lab["split"].to_numpy()
    blocks = {k: (v.tocsr() if sp.issparse(v) else v) for k, v in blocks.items()}
    fit, te = np.flatnonzero(split != "test"), np.flatnonzero(split == "test")
    return scores(y[te], fit_predict(blocks, y, fit, te, seed))
