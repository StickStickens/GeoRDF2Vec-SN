"""Sparse, walk-free node features for the labelled nodes.

- neighbourhood(): bag of (path, node) tokens up to 2 hops, the explicit version of what short walks see.
- words(): words of the string literals within 1 or 2 hops (the text the walks only see as whole literals).
- geo(): coordinates and multi-scale grid-cell one-hots of each labelled node's location.
Each returns a csr matrix with one row per labels.csv row and a list of feature names.
"""

import re
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from research.common import labels, triples
from research.embed import STRING_KIND, literal_text
from preprocessing.load import ENTITY, WKT

SKIP_VALUE = re.compile(r"base64Image|wktLiteral|XMLLiteral")


def _matrix(node_idx: np.ndarray, feats: np.ndarray, n: int, min_df: int = 2):
    f = pd.Series(feats)
    df = pd.Series(node_idx).groupby(f.to_numpy()).nunique()
    keep = df[df >= min_df].index
    m = f.isin(keep).to_numpy()
    cols, names = pd.factorize(f[m])
    X = sp.csr_matrix((np.ones(m.sum()), (node_idx[m], cols)), shape=(n, len(names)))
    X.data[:] = 1.0  # binary
    X.sum_duplicates()
    X.data[:] = 1.0
    return X, list(names)


def _edges(dataset: str):
    t = triples(dataset)
    value = np.where(t["object_kind"].str.contains(SKIP_VALUE.pattern), "<" + t["object_kind"].str.rsplit("#", n=1).str[-1] + ">",
                     t["object"].to_numpy())
    return t.assign(value=value)


@lru_cache(None)
def hop_rows(dataset: str, hops: int = 2, max_hub: int | None = None) -> pd.DataFrame:
    """(row, feature) pairs: 1-hop out 'p=o', 1-hop in '^p=s', and 2-hop 'p1.p2=o2' through entity neighbours.
    max_hub: skip 2-hop expansion through neighbours with more than this many edges."""
    lab = labels(dataset)
    row_of = pd.Series(np.arange(len(lab)), index=lab["node"])
    t = _edges(dataset)
    out = t[t["subject"].isin(row_of.index)]
    inn = t[t["object"].isin(row_of.index)]
    parts = [pd.DataFrame({"row": row_of[out["subject"]].to_numpy(), "f": ("" + out["predicate"] + "=" + out["value"]).to_numpy()}),
             pd.DataFrame({"row": row_of[out["subject"]].to_numpy(), "f": ("" + out["predicate"]).to_numpy()}),
             pd.DataFrame({"row": row_of[inn["object"]].to_numpy(), "f": ("^" + inn["predicate"] + "=" + inn["subject"]).to_numpy()}),
             pd.DataFrame({"row": row_of[inn["object"]].to_numpy(), "f": ("^" + inn["predicate"]).to_numpy()})]
    if hops >= 2:
        first = pd.concat([pd.DataFrame({"row": row_of[out["subject"]].to_numpy(), "p1": out["predicate"].to_numpy(), "n": out["object"].to_numpy(),
                                         "k": out["object_kind"].to_numpy()}),
                           pd.DataFrame({"row": row_of[inn["object"]].to_numpy(), "p1": "^" + inn["predicate"].to_numpy(), "n": inn["subject"].to_numpy(),
                                         "k": ENTITY})])
        first = first[first["k"] == ENTITY]
        deg = pd.concat([t["subject"], t["object"]]).value_counts()
        if max_hub:
            first = first[first["n"].map(deg).fillna(0) <= max_hub]
        sub = t[t["subject"].isin(first["n"].unique())][["subject", "predicate", "value"]]
        two = first.merge(sub, left_on="n", right_on="subject")
        parts.append(pd.DataFrame({"row": two["row"].to_numpy(), "f": (two["p1"] + "." + two["predicate"] + "=" + two["value"]).to_numpy()}))
        parts.append(pd.DataFrame({"row": two["row"].to_numpy(), "f": (two["p1"] + "." + two["predicate"]).to_numpy()}))
    return pd.concat(parts, ignore_index=True).drop_duplicates()


def neighbourhood(dataset: str, hops: int = 2, min_df: int = 2, max_hub: int | None = None, tfidf: bool = True):
    r = hop_rows(dataset, hops, max_hub)
    X, names = _matrix(r["row"].to_numpy(), r["f"].to_numpy(), len(labels(dataset)), min_df)
    if tfidf:
        idf = np.log((1 + X.shape[0]) / (1 + np.asarray((X > 0).sum(0)).ravel())) + 1
        X = normalize(X.multiply(idf).tocsr())
    return X, names


def literal_texts(dataset: str, hops: int = 2) -> pd.Series:
    """All string-literal text within `hops` of each labelled node, joined per node."""
    lab = labels(dataset)
    row_of = pd.Series(np.arange(len(lab)), index=lab["node"])
    t = triples(dataset)
    t = t.assign(is_str=t["object_kind"].str.match(STRING_KIND))
    out = t[t["subject"].isin(row_of.index)]
    s = out[out["is_str"]]
    texts = [pd.DataFrame({"row": row_of[s["subject"]].to_numpy(), "text": s["object"].to_numpy()})]
    if hops >= 2:
        e = out[out["object_kind"].eq(ENTITY)]
        inn = t[t["object"].isin(row_of.index)]
        n1 = pd.concat([pd.DataFrame({"row": row_of[e["subject"]].to_numpy(), "n": e["object"].to_numpy()}),
                        pd.DataFrame({"row": row_of[inn["object"]].to_numpy(), "n": inn["subject"].to_numpy()})])
        deg = pd.concat([t["subject"], t["object"]]).value_counts()
        n1 = n1[n1["n"].map(deg).fillna(0) <= 1000]  # do not read the text of hubs such as cities
        lit = t[t["is_str"] & t["subject"].isin(n1["n"].unique())][["subject", "object"]]
        two = n1.merge(lit, left_on="n", right_on="subject")
        texts.append(pd.DataFrame({"row": two["row"].to_numpy(), "text": two["object"].to_numpy()}))
    allt = pd.concat(texts).drop_duplicates()
    allt["text"] = allt["text"].map(literal_text)
    return allt.groupby("row")["text"].agg(" ".join).reindex(np.arange(len(lab)), fill_value="")


def words(dataset: str, hops: int = 2, ngram=(1, 1), min_df: int = 2, char: bool = False):
    docs = literal_texts(dataset, hops)
    vec = (TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, sublinear_tf=True, max_features=200_000) if char else
           TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", ngram_range=ngram, min_df=min_df, sublinear_tf=True, lowercase=True))
    X = vec.fit_transform(docs.to_numpy())
    return X.tocsr(), list(vec.get_feature_names_out())


def geo(lonlat: np.ndarray, sizes=(2, 5, 10, 25, 50, 100)):
    """One-hot grid cells at several sizes (km) of each node's location; rows without a location stay empty."""
    lon, lat = lonlat[:, 0], lonlat[:, 1]
    ok = ~np.isnan(lon)
    rows, feats = [], []
    for km in sizes:
        x = np.floor(np.radians(lon[ok]) * np.cos(np.radians(52.0)) * 6371.0 / km).astype(int)
        y = np.floor(np.radians(lat[ok]) * 6371.0 / km).astype(int)
        rows.append(np.flatnonzero(ok))
        feats.append(np.array([f"{km}:{a}_{b}" for a, b in zip(x, y)]))
    X, names = _matrix(np.concatenate(rows), np.concatenate(feats), len(lonlat), min_df=1)
    return normalize(X), names
