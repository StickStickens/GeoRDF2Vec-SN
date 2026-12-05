"""Random vs spatial-block CV over train + valid (experiments/evaluate.py protocol) for any feature matrix or
stacked blocks. C: inner 3-fold CV (grouped by block in the block protocol)."""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from experiments.evaluate import REPEATS, folds, labelled_locations
from research.common import RESULTS, labels, logistic, scores
from research import stacking as S


def run(dataset: str, name: str, X=None, blocks: dict | None = None, make=None, grid=(0.1, 1, 10, 100), repeats: int = REPEATS):
    make = make or (lambda C: logistic(C, scale=False))
    lab = labels(dataset)
    use = np.flatnonzero(lab["split"].to_numpy() != "test")
    y = lab["class"].to_numpy()[use]
    xy = labelled_locations(dataset, lab["node"])[use]
    if X is not None:
        X = (X.tocsr() if sp.issparse(X) else X)[use]
    if blocks is not None:
        blocks = {k: (v.tocsr() if sp.issparse(v) else v)[use] for k, v in blocks.items()}
    rows = []
    for protocol in ["random", "spatial_blocks"]:
        for r in range(repeats):
            per = []
            for tr, te, g in folds(protocol, y, xy, r, dataset):
                if blocks is not None:
                    pred = S.fit_predict(blocks, y, tr, te, r)
                else:
                    inner = StratifiedGroupKFold(3) if g is not None else StratifiedKFold(3)
                    best = max(grid, key=lambda C: np.mean([f1_score(y[tr][b], make(C).fit(X[tr][a], y[tr][a]).predict(X[tr][b]), average="macro")
                                                            for a, b in inner.split(X[tr], y[tr], g)]))
                    pred = make(best).fit(X[tr], y[tr]).predict(X[te])
                per.append(scores(y[te], pred))
            rows.append({"dataset": dataset, "name": name, "protocol": protocol, "repeat": r, **pd.DataFrame(per).mean().to_dict()})
    out = pd.DataFrame(rows)
    path = RESULTS / "spatial_cv.csv"
    out.to_csv(path, mode="a", header=not path.exists(), index=False)
    m = out.groupby("protocol")["macro_f1"].mean()
    print(f"{dataset:8s} {name:35s} random {m['random']:.3f}  blocks {m['spatial_blocks']:.3f}  drop {m['random'] - m['spatial_blocks']:.3f}", flush=True)
    return out
