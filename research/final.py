"""Final comparison: validation (run.py protocol; BGS+ 5-fold x10) and the test split, scored once, for the
methods kept after screening. Writes research/results/final.csv.

    uv run python -m research.final
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from research import blocks as B
from research import geo_context as G
from research import selftrain as ST
from research import stacking as S
from research.common import RESULTS, RUNS, logistic, test, validate

lin = lambda C: logistic(C, scale=False)  # noqa: E731
GRID = [0.1, 1, 10, 100]
EMB_GRID = [0.001, 0.01, 0.1, 1, 10]


def encoder(ds, short):
    p = RUNS / "text" / f"{ds}_{short}_all.npy"
    return sp.csr_matrix(np.load(p)) if p.exists() else None


def methods(ds: str) -> dict:
    """name -> (family, kind, args). kind: single (X, grid) | stack (blocks) | self (text, final, kwargs)."""
    w = "words1" if ds == "dmg777k" else "words2"
    W = B.block(ds, w)
    m = {}
    for cfg, label in [("rdf2vec_tl", "RDF2Vec, walks through literals"), ("rdf2vec_tl_text", "RDF2Vec + word nodes"),
                       ("geo_best_text", "GeoRDF2Vec best + word nodes")]:
        if (RUNS / ds / f"{cfg}_seed0.npz").exists():
            m[label] = ("walk", "single", (B.block(ds, f"emb:{cfg}:0"), EMB_GRID))
    m["Neighbourhood bag, 2 hops"] = ("structure", "single", (B.block(ds, "neigh2"), GRID))
    m["Grid cells (location only)"] = ("geo", "single", (B.block(ds, "grid"), GRID))
    m["Geo-context text (k=10)"] = ("geo", "single", (G.block(ds, 10), GRID))
    for short, label in [("minilm", "Sentence encoder MiniLM"), ("e5s", "Sentence encoder e5-small")]:
        E = encoder(ds, short)
        if E is not None:
            m[label] = ("text", "single", (E, GRID))
    m[f"Words TF-IDF ({w[-1]} hop{'s' if w[-1] == '2' else ''})"] = ("text", "single", (W, GRID))
    m["Stack: words + grid"] = ("fusion", "stack", {w: W, "grid": B.block(ds, "grid")})
    m["Stack: words + geo-context"] = ("fusion", "stack", {w: W, "geoctx": G.block(ds, 10)})
    if (RUNS / ds / "rdf2vec_tl_seed0.npz").exists():
        m["Stack: words + walk embedding"] = ("fusion", "stack", {w: W, "emb": B.block(ds, "emb:rdf2vec_tl:0")})
    ct = 100 if ds == "dmg777k" else 10
    m["Self-training: words"] = ("self", "self", (W, None, dict(C_text=ct)))
    m["Self-training: words + 0.3 neighbourhood"] = ("self", "self", (W, B.combine(ds, {w: 1, "neigh2": 0.3}), dict(C_text=ct, C_final=ct)))
    return m


def main():
    rows = []
    for ds in ["dmg777k", "bgs"]:
        for name, (family, kind, args) in methods(ds).items():
            if kind == "single":
                X, grid = args
                v = validate(ds, X, make=lin, grid=grid, repeats=10)
                t = test(ds, X, C=v.get("C") if ds == "dmg777k" else None, make=lin, grid=grid)
            elif kind == "stack":
                v, t = S.validate(ds, args, repeats=10), S.test(ds, args)
            else:
                text, final, kw = args
                v, t = ST.validate(ds, text, final, repeats=10, **kw), ST.test(ds, text, final, **kw)
            rows.append({"dataset": ds, "method": name, "family": family, "valid_macro_f1": v["macro_f1"], "valid_accuracy": v["accuracy"],
                         "test_macro_f1": t["macro_f1"], "test_accuracy": t["accuracy"], "test_mcc": t["mcc"]})
            print(f"{ds:8s} {name:45s} valid {v['macro_f1']:.3f}  test {t['macro_f1']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "final.csv", index=False)


if __name__ == "__main__":
    main()
