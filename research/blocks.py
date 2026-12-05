"""Feature blocks for fusion, each row-normalised so that block weights are comparable."""

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler, normalize

from experiments.evaluate import labelled_locations
from research import features as F
from research.common import labels, load_vectors


@lru_cache(None)
def lonlat(dataset: str) -> np.ndarray:
    """Longitude/latitude of each labelled node after relation-aware flooding (as the spatial CV uses)."""
    xy = labelled_locations(dataset, labels(dataset)["node"])  # km on a tangent plane
    return xy


def grid(dataset: str, sizes=(2, 5, 10, 25, 50, 100)) -> sp.csr_matrix:
    xy = lonlat(dataset)
    rows, feats = [], []
    for km in sizes:
        cx, cy = np.floor(xy[:, 0] / km).astype(int), np.floor(xy[:, 1] / km).astype(int)
        rows.append(np.arange(len(xy)))
        feats.append(np.char.add(np.char.add(f"{km}:", cx.astype(str)), np.char.add("_", cy.astype(str))))
    X, _ = F._matrix(np.concatenate(rows), np.concatenate(feats), len(xy), min_df=1)
    return normalize(X)


def dense(X: np.ndarray) -> sp.csr_matrix:
    """Standardise, then scale so that a row has unit norm on average."""
    Z = StandardScaler().fit_transform(X)
    return sp.csr_matrix(Z / np.sqrt(Z.shape[1]))


@lru_cache(None)
def block(dataset: str, name: str) -> sp.csr_matrix:
    if name == "words1":
        return F.words(dataset, 1)[0]
    if name == "words2":
        return F.words(dataset, 2)[0]
    if name == "words12":  # 1-bigrams on 1 hop
        return F.words(dataset, 1, ngram=(1, 2))[0]
    if name == "neigh2":
        return F.neighbourhood(dataset, 2)[0]
    if name == "grid":
        return grid(dataset)
    if name.startswith("emb:"):  # emb:<config>:<seed>
        _, config, seed = name.split(":")
        return dense(load_vectors(dataset, config, int(seed)))
    raise KeyError(name)


def combine(dataset: str, weights: dict) -> sp.csr_matrix:
    return sp.hstack([w * block(dataset, b) for b, w in weights.items() if w]).tocsr()
