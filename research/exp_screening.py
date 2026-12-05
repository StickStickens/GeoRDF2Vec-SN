"""Screening of the walk-free ideas (fast; validation only; BGS+ 5-fold x3). Appends to research/results/log.jsonl.

    uv run python -m research.exp_screening
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from research import blocks as B
from research import features as F
from research import geo_context as G
from research import propagate as PR
from research import selftrain as ST
from research import stacking as S
from research.common import RUNS, labels, log, logistic, triples, validate
from research.embed import literal_text

lin = lambda C: logistic(C, scale=False)  # noqa: E731
GRID = [0.1, 1, 10, 100]


def v(ds, X, grid=GRID):
    return validate(ds, X, make=lin, grid=grid, repeats=3)


def main():
    for ds in ["dmg777k", "bgs"]:
        w = "words1" if ds == "dmg777k" else "words2"
        W = B.block(ds, w)
        # 1. what carries signal
        log(ds, "neighbourhood bag, 1 hop", v(ds, F.neighbourhood(ds, 1)[0]))
        log(ds, "neighbourhood bag, 2 hops", v(ds, B.block(ds, "neigh2")))
        log(ds, "words, 1 hop", v(ds, B.block(ds, "words1")))
        log(ds, "words, 2 hops", v(ds, B.block(ds, "words2")))
        log(ds, "words, 1+2-grams", v(ds, F.words(ds, 1 if ds == "dmg777k" else 2, ngram=(1, 2))[0]))
        log(ds, "char 3-5-grams, 2 hops", v(ds, F.words(ds, 2, char=True)[0]))
        log(ds, "grid cells", v(ds, B.block(ds, "grid")))
        log(ds, "geo-context text k=10", v(ds, G.block(ds, 10)))
        for short in ["minilm", "e5s"]:
            p = RUNS / "text" / f"{ds}_{short}_all.npy"
            if p.exists():
                log(ds, f"sentence encoder {short}", v(ds, sp.csr_matrix(np.load(p))))
        # 2. expected-walk text features (uniform vs GeoRDF2Vec weights)
        g, X, _, _ = PR.graph_and_text(ds)
        rows = pd.Series(np.arange(len(g.keys)), index=g.keys).reindex(labels(ds)["node"]).to_numpy()
        for wts in ["uniform", "geo"]:
            P = PR.transition(ds, wts)
            R1 = P[rows]
            R2 = R1 @ P
            log(ds, f"expected-walk words, steps 1-2, {wts}", v(ds, sp.hstack([normalize(R1 @ X), normalize(R2 @ X)]).tocsr()))
        # 3. fusion by concatenation and by stacking
        for other in ["neigh2", "grid"]:
            log(ds, f"concat words + 0.5 {other}", v(ds, B.combine(ds, {w: 1, other: 0.5})))
            log(ds, f"stack words + {other}", S.validate(ds, {w: W, other: B.block(ds, other)}))
        log(ds, "stack words + geo-context", S.validate(ds, {w: W, "geoctx": G.block(ds, 10)}))
        if (RUNS / ds / "rdf2vec_tl_seed0.npz").exists():
            E = B.block(ds, "emb:rdf2vec_tl:0")
            log(ds, "walk embedding rdf2vec_tl (seed 0)", validate(ds, E, make=lin, grid=[0.001, 0.01, 0.1, 1, 10], repeats=3))
            log(ds, "concat words + 0.5 walk embedding", v(ds, B.combine(ds, {w: 1, "emb:rdf2vec_tl:0": 0.5})))
            log(ds, "stack words + walk embedding", S.validate(ds, {w: W, "emb": E}))
        # 4. self-training
        ct = 100 if ds == "dmg777k" else 10
        log(ds, "self-training: words", ST.validate(ds, W, C_text=ct))
        log(ds, "self-training: words + 0.3 neighbourhood", ST.validate(ds, W, B.combine(ds, {w: 1, "neigh2": 0.3}), C_text=ct, C_final=ct))
    # 5. dmg777k: head words of the description
    ds = "dmg777k"
    lab, t = labels(ds), triples(ds)
    row = pd.Series(np.arange(len(lab)), index=lab["node"])
    d = t[t["subject"].isin(row.index) & t["predicate"].str.endswith("/description")]
    txt = pd.Series(d["object"].map(literal_text).to_numpy(), index=row[d["subject"]].to_numpy())
    head = txt.map(lambda s: " ".join(re.findall(r"[^\W\d_]{2,}", s)[:6])).groupby(level=0).agg(" ".join).reindex(range(len(lab)), fill_value="")
    H = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(head)
    log(ds, "first 6 words of the description", v(ds, H))
    log(ds, "words + 0.5 first 6 words", v(ds, sp.hstack([B.block(ds, "words1"), 0.5 * H]).tocsr()))


if __name__ == "__main__":
    main()
