"""Walk embeddings for the advanced research: the experiments/run.py pipeline plus graph augmentations and
more word2vec options. Vectors of the labelled nodes go to research/runs/<dataset>/<config>_seed<k>.npz.

    uv run python -m research.embed dmg777k rdf2vec_tl geo_best_hubs10 --seeds 0

New options (on top of experiments.run.DEFAULTS):
  text_tokens   split string literals into word nodes: literal -hasToken-> tok:<word>  (Portisch et al. 2022)
  token_max_df  drop words found in more than this share of string literals (stop words, hubs)
  num_bins      numeric/year literals -> quantile bin node per predicate: literal -inBin-> bin:<pred>:<q>
  geo_cells     list of grid sizes in km; each located entity gets an edge entity -inCell-> cell:<km>:<i>_<j>
  geo_cell_src  "own" (entities with their own geometry) or "flood" (relation-aware flooded, reliable only)
  sg, negative, window, epochs, vector_size   word2vec
Flooding and spatial weights are always computed on the graph before augmentation; augmented nodes
(tokens, bins) have no location, cells sit at their centre.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from experiments import geo
from experiments.run import CONFIGS as KS_CONFIGS
from experiments.run import DATA_DIRS, DEFAULTS, CHUNK_STARTS, Graph, flood_graph, load_triples, random_walks, write_walks
from preprocessing.load import ENTITY, WKT

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "research" / "runs"
TL = dict(direction="through_literals", start="entities", return_at_dead_end=True)
EXTRA = dict(text_tokens=False, token_max_df=0.02, num_bins=0, geo_cells=(), geo_cell_src="own", geo_near=0, sg=0, negative=5)
BEST = {**TL, "flood": "relation_aware", "weights": "minmax", "strip_lang": True, "drop_hubs": 10}
CONFIGS = {
    "rdf2vec_tl": TL,
    "geo_best_hubs10": BEST,
    # graph augmentations
    "rdf2vec_tl_text": {**TL, "text_tokens": True},
    "rdf2vec_tl_cells": {**TL, "geo_cells": (2, 10, 50)},
    "rdf2vec_tl_text_cells": {**TL, "text_tokens": True, "geo_cells": (2, 10, 50)},
    "geo_best_text": {**BEST, "text_tokens": True},
    "geo_best_text_cells": {**BEST, "text_tokens": True, "geo_cells": (2, 10, 50)},
    # geo-context inside the walks: each peer entity -near-> its k nearest peers (research/geo_context.py)
    "rdf2vec_tl_text_near": {**TL, "text_tokens": True, "geo_near": 5},
    # word2vec variants
    "rdf2vec_tl_sg": {**TL, "sg": 1, "walks_per_node": 50},
    "rdf2vec_tl_w50": {**TL, "walks_per_node": 50},
}

STRING_KIND = re.compile(r"^(plain|@.*)$")
WORD = re.compile(r"[^\W\d_]{3,}")
NUMERIC_KIND = re.compile(r"(integer|int|decimal|double|float|gYear|nonNegativeInteger|positiveInteger)$")


def literal_text(key: str) -> str:
    """The lexical form of a literal key such as '"Kaai 43"@nl-nl' or '"5"^^<...>'."""
    m = re.match(r'^"(.*)"(?:@[\w-]+|\^\^<[^>]*>)?$', key, re.S)
    return m.group(1) if m else key


def augment(triples: pd.DataFrame, params: dict, processed: Path, info: dict) -> pd.DataFrame:
    extra = []
    if params["text_tokens"]:
        lit = triples.loc[triples["object_kind"].str.match(STRING_KIND), "object"].drop_duplicates()
        words = lit.map(lambda k: sorted(set(WORD.findall(literal_text(k).lower()))))
        pairs = words.explode().dropna()
        df = pairs.value_counts()
        keep = df[(df >= 2) & (df <= params["token_max_df"] * len(lit))].index
        pairs = pairs[pairs.isin(keep)]
        extra.append(pd.DataFrame({"subject": pairs.index.map(lit.get), "predicate": "aug:hasToken",
                                   "object": "tok:" + pairs.to_numpy(), "object_kind": ENTITY}))
        info.update(text_literals=len(lit), tokens=len(keep), token_edges=len(pairs))
    if params["num_bins"]:
        num = triples[triples["object_kind"].str.contains(NUMERIC_KIND)][["predicate", "object"]].drop_duplicates()
        val = pd.to_numeric(num["object"].map(literal_text), errors="coerce")
        num = num.assign(v=val).dropna()
        rows = []
        for p, g in num.groupby("predicate"):
            if g["v"].nunique() < 5:
                continue
            q = pd.qcut(g["v"].rank(method="first"), params["num_bins"], labels=False)
            rows.append(pd.DataFrame({"subject": g["object"], "predicate": "aug:inBin", "object": "bin:" + p + ":" + q.astype(str),
                                      "object_kind": ENTITY}))
        if rows:
            extra.append(pd.concat(rows))
    out = pd.concat([triples, *extra], ignore_index=True) if extra else triples
    # Literals that became subjects of aug edges must be entities for the walker's is_entity flag; that flag
    # only controls start nodes, and starts are taken from the original entities below.
    return out


def cell_edges(keys: np.ndarray, lon: np.ndarray, lat: np.ndarray, sizes) -> pd.DataFrame:
    ok = ~np.isnan(lon)
    rows = []
    lat0 = np.nanmean(lat)
    for km in sizes:
        x = np.floor(np.radians(lon[ok]) * np.cos(np.radians(lat0)) * 6371.0 / km).astype(int)
        y = np.floor(np.radians(lat[ok]) * 6371.0 / km).astype(int)
        rows.append(pd.DataFrame({"subject": keys[ok], "predicate": f"aug:inCell{km}",
                                  "object": [f"cell:{km}:{a}_{b}" for a, b in zip(x, y)], "object_kind": ENTITY}))
    return pd.concat(rows, ignore_index=True)


def run(dataset: str, config: str, seed: int, params: dict | None = None) -> Path:
    params = {**DEFAULTS, **EXTRA, **(params or CONFIGS.get(config) or KS_CONFIGS[config])}
    out_dir = RUNS / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{config}_seed{seed}.npz"
    if out.exists():
        return out
    data_dir = DATA_DIRS[dataset]
    processed = data_dir / "processed"
    info, timings = {}, {}
    t = time.time()
    triples = load_triples(processed, params, info)
    base = Graph.from_triples(triples, params["direction"])
    entity_keys = base.keys[base.is_entity]

    flooded = None
    if params["flood"] or (params["geo_cells"] and params["geo_cell_src"] == "flood"):
        fp = {**params, "flood": params["flood"] or "relation_aware"}
        flooded = flood_graph(base, fp, processed, RUNS / "_flood" / dataset, info)

    aug = augment(triples, params, processed, info)
    if params["geo_cells"]:
        if params["geo_cell_src"] == "own":
            own = geo.own_locations(triples, pd.read_parquet(processed / "geometries.parquet"))
            keys, lon, lat = own.index.to_numpy(), own["lon"].to_numpy(), own["lat"].to_numpy()
        else:
            ent = base.is_entity & ~flooded.unreliable
            keys, lon, lat = base.keys[ent], flooded.lon[ent], flooded.lat[ent]
        cells = cell_edges(keys, lon, lat, params["geo_cells"])
        aug = pd.concat([aug, cells], ignore_index=True)
        info["cell_edges"] = len(cells)
    if params["geo_near"]:
        from sklearn.neighbors import NearestNeighbors
        from research.geo_context import peers
        peer, xy, _, _ = peers(dataset)
        _, idx = NearestNeighbors(n_neighbors=params["geo_near"] + 1).fit(xy).kneighbors(xy)
        near = pd.DataFrame({"subject": np.repeat(peer.to_numpy(), params["geo_near"]), "predicate": "aug:near",
                             "object": peer.to_numpy()[idx[:, 1:].ravel()], "object_kind": ENTITY})
        aug = pd.concat([aug, near], ignore_index=True)
        info["near_edges"] = len(near)
    graph = Graph.from_triples(aug, params["direction"]) if aug is not triples else base
    starts = np.flatnonzero(pd.Index(graph.keys).isin(entity_keys)) if params["start"] == "entities" else np.arange(len(graph.keys))
    if params["start"] == "entities":
        # cells are walk-able nodes but not start nodes; tokens/bins likewise
        pass
    counts = np.full(len(starts), params["walks_per_node"])
    timings["graph_s"] = time.time() - t

    prefix = None
    if params["flood"]:
        pos = pd.Series(np.arange(len(base.keys)), index=base.keys).reindex(graph.keys).to_numpy()
        has = ~np.isnan(pos)
        lon = np.full(len(graph.keys), np.nan)
        lat = np.full(len(graph.keys), np.nan)
        lon[has], lat[has] = flooded.lon[pos[has].astype(int)], flooded.lat[pos[has].astype(int)]
        weights = geo.minmax_weights(geo.edge_distances_km(lon, lat, graph.src, graph.dst), graph.indptr)
        prefix = np.concatenate([[0.0], np.cumsum(weights)])

    t = time.time()
    rng = np.random.default_rng(seed)
    walk_file = out_dir / f"{config}_seed{seed}.walks.txt"
    tokens = 0
    with walk_file.open("w") as handle:
        for i in range(0, len(starts), CHUNK_STARTS):
            nodes, rels = random_walks(graph, starts[i: i + CHUNK_STARTS], counts[i: i + CHUNK_STARTS], params["depth"], rng,
                                       no_backtrack=params["direction"] != "forward", return_at_dead_end=params["return_at_dead_end"],
                                       prefix=prefix, stop=None)
            tokens += write_walks(nodes, rels, handle)
    timings["walks_s"] = time.time() - t
    t = time.time()
    model = Word2Vec(corpus_file=str(walk_file), vector_size=params["vector_size"], window=params["window"], min_count=0,
                     workers=os.cpu_count(), epochs=params["epochs"], seed=seed, sg=params["sg"], negative=params["negative"])
    walk_file.unlink()
    timings["word2vec_s"] = time.time() - t

    labels = pd.read_csv(processed / "labels.csv")
    ids = pd.Series(np.arange(len(graph.keys)), index=graph.keys).reindex(labels["node"]).to_numpy()
    zero = np.zeros(params["vector_size"], np.float32)
    toks = [f"n{int(i)}" if not np.isnan(i) else None for i in ids]
    X = np.stack([model.wv[t] if t in model.wv.key_to_index else zero for t in toks])
    info["labelled_without_vector"] = int(sum(t not in model.wv.key_to_index for t in toks))
    np.savez_compressed(out, node=labels["node"].to_numpy(), vectors=X)
    meta = {"dataset": dataset, "config": config, "seed": seed, "params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()},
            "tokens": tokens, "nodes": len(graph.keys), "edges": len(graph.dst), "info": info, "timings": timings}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"{dataset} {config} seed{seed}: {tokens / 1e6:.0f}M tokens, word2vec {timings['word2vec_s'] / 60:.1f} min", flush=True)
    return out


def main():
    import logging
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    logging.getLogger("gensim").setLevel(logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=sorted(DATA_DIRS))
    p.add_argument("configs", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = p.parse_args()
    for c in a.configs:
        for s in a.seeds:
            run(a.dataset, c, s)


if __name__ == "__main__":
    main()
