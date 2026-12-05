"""Transductive self-training. A text model labels the confident unlabelled nodes (labels of those nodes
are never read); a final model, on text and optionally other blocks, is fit on true + pseudo labels.

fit_predict(...) is used both for validation (true labels: train only; pool: all non-train nodes) and for
test (true labels: train + valid; pool: test nodes). On BGS+ the pool is the held-out fold plus test.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold

from research.common import labels, scores


def fit_predict(text, final, y, known, pool, target, C_text=100, C_final=100, thr=0.9, rounds=3):
    """text, final: csr matrices over all labelled-file rows. known: indices with true labels.
    pool: indices that may get pseudo labels. target: indices to predict."""
    m = LogisticRegression(C=C_text, max_iter=3000).fit(text[known], y[known])
    for _ in range(rounds):
        P = m.predict_proba(text[pool])
        conf = P.max(1) >= thr
        idx = np.concatenate([known, pool[conf]])
        yy = np.concatenate([y[known], m.classes_[P.argmax(1)][conf]])
        m = LogisticRegression(C=C_text, max_iter=3000).fit(text[idx], yy)
    if final is text:
        return m.predict(text[target]), int(conf.sum())
    f = LogisticRegression(C=C_final, max_iter=3000).fit(final[idx], yy)
    return f.predict(final[target]), int(conf.sum())


def validate(dataset, text, final=None, repeats=3, **kw):
    final = text if final is None else final
    lab = labels(dataset)
    y, s = lab["class"].to_numpy(), lab["split"].to_numpy()
    if dataset == "dmg777k":
        tr, va = np.flatnonzero(s == "train"), np.flatnonzero(s == "valid")
        pred, n = fit_predict(text, final, y, tr, np.flatnonzero(s != "train"), va, **kw)
        return {**scores(y[va], pred), "pseudo": n}
    use = np.flatnonzero(s != "test")
    rows = []
    for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=0).split(use, y[use]):
        pool = np.concatenate([use[b], np.flatnonzero(s == "test")])
        pred, n = fit_predict(text, final, y, use[a], pool, use[b], **kw)
        rows.append(scores(y[use[b]], pred))
    return pd.DataFrame(rows).mean().to_dict()


def test(dataset, text, final=None, **kw):
    final = text if final is None else final
    lab = labels(dataset)
    y, s = lab["class"].to_numpy(), lab["split"].to_numpy()
    known, te = np.flatnonzero(s != "test"), np.flatnonzero(s == "test")
    pred, n = fit_predict(text, final, y, known, te, te, **kw)
    return {**scores(y[te], pred), "pseudo": n}
