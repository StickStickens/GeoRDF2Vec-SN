"""Geo-contextual text: mean TF-IDF words of the k nearest peer entities (same rdf:type as the labelled
nodes, labelled or not; no labels are used), located by relation-aware flooding.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from experiments.run import CONFIGS, DATA_DIRS, DEFAULTS, Graph, flood_graph, load_triples
from research.common import labels, triples
from research.embed import STRING_KIND, literal_text

TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


@lru_cache(None)
def peers(dataset: str):
    """Peer entities, their (x, y) km, and their 1-hop literal text."""
    t, lab = triples(dataset), labels(dataset)
    peer_type = lab["node"].str.rsplit("/", n=1).str[0].value_counts().index[0] + "/"  # URI namespace of the labelled nodes
    subjects = pd.Index(t["subject"].unique())
    peer = subjects[subjects.str.startswith(peer_type)].union(lab["node"])
    params = {**DEFAULTS, **CONFIGS["geo_relation_aware"]}
    processed = DATA_DIRS[dataset] / "processed"
    g = Graph.from_triples(load_triples(processed, params, {}), "forward")
    fl = flood_graph(g, params, processed, DATA_DIRS[dataset] / "runs" / "_flood", {})
    ids = pd.Series(np.arange(len(g.keys)), index=g.keys).reindex(peer).to_numpy()
    ok = ~np.isnan(ids.astype(float))
    ids = ids[ok].astype(int)
    keep = ~np.isnan(fl.lon[ids]) & ~fl.unreliable[ids]
    peer, ids = peer[ok][keep], ids[keep]
    lon, lat = fl.lon[ids], fl.lat[ids]
    xy = np.column_stack([np.radians(lon - lon.mean()) * np.cos(np.radians(lat.mean())), np.radians(lat - lat.mean())]) * 6371.0
    s = t[t["subject"].isin(peer) & t["object_kind"].str.match(STRING_KIND)]
    docs = s.assign(x=s["object"].map(literal_text)).groupby("subject")["x"].agg(" ".join).reindex(peer, fill_value="")
    return peer, xy, docs, peer_type


def block(dataset: str, k: int = 10, max_km: float | None = None, decay_km: float | None = None) -> sp.csr_matrix:
    """decay_km: weight neighbours by exp(-distance / decay_km) instead of equally."""
    peer, xy, docs, _ = peers(dataset)
    X = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", min_df=2, sublinear_tf=True).fit_transform(docs.to_numpy())
    lab = labels(dataset)
    pos = pd.Series(np.arange(len(peer)), index=peer).reindex(lab["node"]).to_numpy()
    has = ~np.isnan(pos.astype(float))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(xy)
    dist, idx = nn.kneighbors(xy[pos[has].astype(int)])
    dist, idx = dist[:, 1:], idx[:, 1:]  # drop the node itself
    w = np.ones_like(dist) if max_km is None else (dist <= max_km).astype(float)
    if decay_km:
        w = w * np.exp(-dist / decay_km)
    rows = np.repeat(np.flatnonzero(has), k)
    A = sp.csr_matrix((w.ravel(), (rows, idx.ravel())), shape=(len(lab), len(peer)))
    return normalize(normalize(A, norm="l1") @ X)
