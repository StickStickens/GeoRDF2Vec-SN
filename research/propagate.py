"""Expected-walk features: what a random walk of the GeoRDF2Vec family would read, computed exactly.

P is the walk's transition matrix on the through-literals graph (uniform, or GeoRDF2Vec's spatial min-max
weights, optionally on the relation-aware / hub-pruned graph). X holds TF-IDF words of each string literal
node (entities have no text of their own). Then row L of P^k X is the expected bag of words a walk from
labelled node L sees at step k (SGC/SIGN-style propagation, but with the walk's own transition probabilities).
Step 1 is kept exact and sparse; later steps use a truncated SVD of X to stay small.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from experiments import geo
from experiments.run import DATA_DIRS, DEFAULTS, Graph, flood_graph, load_triples
from research.common import RUNS, labels
from research.embed import STRING_KIND, literal_text

TL = dict(direction="through_literals", start="entities", return_at_dead_end=True)


@lru_cache(None)
def graph_and_text(dataset: str, drop_hubs: int = 0, strip_lang: bool = False):
    params = {**DEFAULTS, **TL, "drop_hubs": drop_hubs, "strip_lang": strip_lang}
    processed = DATA_DIRS[dataset] / "processed"
    t = load_triples(processed, params, {})
    g = Graph.from_triples(t, "through_literals")
    kinds = pd.concat([pd.Series("entity", index=t["subject"].unique()), t.drop_duplicates("object").set_index("object")["object_kind"]])
    kinds = kinds[~kinds.index.duplicated(keep="last")].reindex(g.keys).fillna("entity")
    is_text = kinds.str.match(STRING_KIND).to_numpy()
    docs = np.where(is_text, pd.Series(g.keys).map(lambda k: literal_text(k) if isinstance(k, str) else "").to_numpy(), "")
    vec = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", min_df=2, sublinear_tf=True)
    X = vec.fit_transform(docs).tocsr().astype(np.float32)
    return g, X, params, processed


def transition(dataset: str, weights: str = "uniform", drop_hubs: int = 0, strip_lang: bool = False, flood: str = "relation_aware",
               alpha: float = 0.0) -> sp.csr_matrix:
    g, X, params, processed = graph_and_text(dataset, drop_hubs, strip_lang)
    w = np.ones(len(g.dst))
    if weights == "geo":
        fl = flood_graph(g, {**params, "flood": flood}, processed, RUNS / "_flood" / dataset, {})
        w = geo.minmax_weights(geo.edge_distances_km(fl.lon, fl.lat, g.src, g.dst), g.indptr)
    if alpha:
        w = w * g.total_degree[g.dst].astype(float) ** -alpha
    P = sp.csr_matrix((w, g.dst, g.indptr), shape=(len(g.keys), len(g.keys)))
    return normalize(P, norm="l1")


@lru_cache(None)
def svd(dataset: str, drop_hubs: int = 0, strip_lang: bool = False, dims: int = 256) -> np.ndarray:
    _, X, _, _ = graph_and_text(dataset, drop_hubs, strip_lang)
    return TruncatedSVD(dims, random_state=0).fit_transform(X).astype(np.float32)


def walk_features(dataset: str, steps: int = 4, weights: str = "uniform", drop_hubs: int = 0, strip_lang: bool = False,
                  flood: str = "relation_aware", dims: int = 256, alpha: float = 0.0) -> dict:
    """Blocks {'w1': sparse exact step-1 words, 'z2'..'z<steps>': dense SVD steps} for the labelled nodes."""
    g, X, _, _ = graph_and_text(dataset, drop_hubs, strip_lang)
    P = transition(dataset, weights, drop_hubs, strip_lang, flood, alpha)
    rows = pd.Series(np.arange(len(g.keys)), index=g.keys).reindex(labels(dataset)["node"]).to_numpy()
    assert not np.isnan(rows.astype(float)).any()
    out = {"w1": normalize(P[rows] @ X)}
    Z = svd(dataset, drop_hubs, strip_lang, dims)
    for k in range(1, steps + 1):
        Z = P @ Z
        if k >= 2:
            out[f"z{k}"] = Z[rows]
    return out


def stack(blocks: dict, keys, scale_dense: bool = True) -> sp.csr_matrix:
    parts = []
    for k in keys:
        B = blocks[k]
        if sp.issparse(B):
            parts.append(B)
        else:
            Bn = normalize(B) if scale_dense else B
            parts.append(sp.csr_matrix(Bn))
    return sp.hstack(parts).tocsr()
