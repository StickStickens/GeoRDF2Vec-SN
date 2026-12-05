"""Shared data loading and the evaluation protocols of experiments/run.py, for any feature matrix.

dmg777k: fit on train, choose C on valid, report valid (as in run.py). BGS+: 5-fold x10 repeated CV over
train + valid with C chosen by an inner 3-fold CV. test(): fit on train + valid, score the test split once.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.run import DATA_DIRS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research" / "results"
RUNS = ROOT / "research" / "runs"
C_GRID = [0.001, 0.01, 0.1, 1, 10]
DATASETS = ["dmg777k", "bgs"]


@lru_cache(None)
def triples(dataset: str) -> pd.DataFrame:
    return pd.read_parquet(DATA_DIRS[dataset] / "processed" / "triples.parquet")


@lru_cache(None)
def labels(dataset: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIRS[dataset] / "processed" / "labels.csv").assign(**{"class": lambda d: d["class"].astype(str)})


def scores(t, p) -> dict:
    return {"macro_f1": f1_score(t, p, average="macro"), "accuracy": accuracy_score(t, p), "mcc": matthews_corrcoef(t, p)}


def logistic(C=1.0, scale=True, **kw):
    lr = LogisticRegression(C=C, max_iter=5000, **kw)
    return make_pipeline(StandardScaler(with_mean=False), lr) if scale else make_pipeline(lr)


def load_vectors(dataset: str, config: str, seed: int) -> np.ndarray:
    z = np.load(RUNS / dataset / f"{config}_seed{seed}.npz", allow_pickle=True)
    assert np.array_equal(z["node"], labels(dataset)["node"].to_numpy())
    return z["vectors"]


def validate(dataset: str, X, seed: int = 0, make=logistic, grid=C_GRID, repeats: int = 10) -> dict:
    """Validation macro F1 etc. with the run.py protocol. make(C) builds the classifier."""
    lab = labels(dataset)
    y, split = lab["class"].to_numpy(), lab["split"].to_numpy()
    X = X.tocsr() if sp.issparse(X) else X
    if dataset == "dmg777k":
        tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "valid")
        best = None
        for C in grid:
            s = scores(y[va], make(C).fit(X[tr], y[tr]).predict(X[va]))
            if best is None or s["macro_f1"] > best["macro_f1"]:
                best = {**s, "C": C}
        return best
    use = np.flatnonzero(np.isin(split, ["train", "valid"]))
    Xu, yu = X[use], y[use]
    rows = []
    for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(Xu, yu):
        inner = StratifiedKFold(3, shuffle=True, random_state=seed)
        best_C, best_f = None, -1
        for C in grid:
            f = np.mean([f1_score(yu[tr][b], make(C).fit(Xu[tr][a], yu[tr][a]).predict(Xu[tr][b]), average="macro")
                         for a, b in inner.split(Xu[tr], yu[tr])])
            if f > best_f:
                best_C, best_f = C, f
        rows.append(scores(yu[te], make(best_C).fit(Xu[tr], yu[tr]).predict(Xu[te])))
    df = pd.DataFrame(rows)
    return {**df.mean().to_dict(), "macro_f1_std_folds": float(df["macro_f1"].std())}


def test(dataset: str, X, C: float | None = None, make=logistic, grid=C_GRID, seed: int = 0) -> dict:
    """Fit on train + valid (C given, or tuned by 5-fold CV there) and score the test split once."""
    lab = labels(dataset)
    y, split = lab["class"].to_numpy(), lab["split"].to_numpy()
    X = X.tocsr() if sp.issparse(X) else X
    fit, te = np.flatnonzero(split != "test"), np.flatnonzero(split == "test")
    if C is None:
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        C = max(grid, key=lambda c: np.mean([f1_score(y[fit][b], make(c).fit(X[fit][a], y[fit][a]).predict(X[fit][b]), average="macro")
                                             for a, b in cv.split(X[fit], y[fit])]))
    return {**scores(y[te], make(C).fit(X[fit], y[fit]).predict(X[te])), "C": C}


def log(dataset: str, name: str, result: dict, file: str = "log.jsonl", **extra) -> None:
    import json
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / file).open("a") as f:
        f.write(json.dumps({"dataset": dataset, "name": name, **extra, **result}, default=str) + "\n")
    print(f"{dataset:8s} {name:45s} F1 {result['macro_f1']:.3f}  acc {result['accuracy']:.3f}", flush=True)
