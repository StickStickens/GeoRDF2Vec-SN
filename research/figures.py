"""Figures for research/REPORT.md, from research/results/*.csv and the team's experiments/results.

    uv run python -m research.figures
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.common import RESULTS, labels
from research import features as F

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "research" / "figures"
KS = ROOT / "experiments" / "results"
NAMES = {"dmg777k": "dmg777k", "bgs": "BGS+"}
COL = {"team": "#9aa5b1", "walk": "#6c8ebf", "text": "#d79b00", "geo": "#82b366", "best": "#b85450"}


def ks_validation() -> pd.DataFrame:
    rows = []
    for ds in ["dmg777k", "bgs"]:
        for p in (KS / ds).glob("*_seed*.json"):
            d = json.loads(p.read_text())
            rows.append({"dataset": ds, "config": d["config"], "macro_f1": d["validation"]["macro_f1"]})
    return pd.DataFrame(rows).groupby(["dataset", "config"])["macro_f1"].agg(["mean", "std"]).reset_index()


def split_shift():
    lab = labels("dmg777k")
    from research.blocks import lonlat
    xy = lonlat("dmg777k")
    docs = F.literal_texts("dmg777k", 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for s, c in [("train", "#9aa5b1"), ("valid", "#d79b00"), ("test", "#b85450")]:
        m = (lab["split"] == s).to_numpy()
        ax[0].scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.5, c=c, label=f"{s} ({m.sum()})")
        ax[1].hist(np.log10(docs[m].str.len().clip(lower=1)), bins=40, histtype="step", lw=2, color=c, density=True, label=s)
    ax[0].set(title="dmg777k: labelled monuments by official split", xlabel="km east", ylabel="km north")
    ax[0].set_aspect("equal")
    ax[0].legend(markerscale=4)
    ax[1].set(title="Length of the monument's literal text", xlabel="log10(characters)", ylabel="density")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "dmg_split_shift.png", dpi=130)


FAMILY_COLOR = {"team": COL["team"], "walk": COL["walk"], "structure": "#8e7cc3", "geo": COL["geo"], "text": COL["text"],
                "fusion": "#c27ba0", "self": COL["best"]}


def overview():
    """Validation and test macro F1 per method, with the team's M4 results for reference."""
    fin = pd.read_csv(RESULTS / "final.csv")
    ksv = ks_validation()
    kst = pd.concat([pd.read_csv(KS / ds / "final_test.csv").assign(dataset=ds) for ds in ["dmg777k", "bgs"]])
    kst = kst.groupby(["dataset", "config"])["macro_f1"].mean()
    team = {"geo_published": "Team M4: GeoRDF2Vec as published", "rdf2vec_through_literals": "Team M4: RDF2Vec through literals",
            "geo_best_hubs10": "Team M4: best (geo_best_hubs10)"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.5))
    for ax, ds in zip(axes, ["dmg777k", "bgs"]):
        rows = [{"method": lab, "family": "team", "valid": ksv.set_index(["dataset", "config"]).loc[(ds, c), "mean"], "test": kst.loc[(ds, c)]}
                for c, lab in team.items()]
        f = fin[fin["dataset"] == ds]
        rows += [{"method": r.method, "family": r.family, "valid": r.valid_macro_f1, "test": r.test_macro_f1} for r in f.itertuples()]
        d = pd.DataFrame(rows).sort_values("valid")
        y = np.arange(len(d))
        ax.barh(y + 0.2, d["valid"], 0.4, color=[FAMILY_COLOR[x] for x in d["family"]], label="validation")
        ax.barh(y - 0.2, d["test"], 0.4, color=[FAMILY_COLOR[x] for x in d["family"]], alpha=0.45, hatch="//", label="test")
        for yi, v, t in zip(y, d["valid"], d["test"]):
            ax.text(v + 0.005, yi + 0.2, f"{v:.3f}", va="center", fontsize=7)
            ax.text(t + 0.005, yi - 0.2, f"{t:.3f}", va="center", fontsize=7, alpha=0.7)
        ax.set_yticks(y, d["method"], fontsize=8)
        ax.set_xlim(0, 1.05)
        ax.set(title=f"{NAMES[ds]}: macro F1 (solid = validation, hatched = test)", xlabel="macro F1")
        ax.grid(axis="x", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOR.values()]
    fig.legend(handles, ["team M4", "walk embedding", "structure", "geography", "text", "fusion", "self-training"],
               loc="lower center", ncol=7, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "overview.png", dpi=130)


def spatial():
    """Random vs spatial-block CV over train + valid."""
    mine = pd.read_csv(RESULTS / "spatial_cv.csv")
    mine = mine.groupby(["dataset", "name", "protocol"])["macro_f1"].mean().unstack("protocol").reset_index()
    ks = []
    for ds in ["dmg777k", "bgs"]:
        k = pd.read_csv(KS / ds / "spatial_cv.csv")
        k = k[k["config"].isin(["kNN on coordinates", "rdf2vec_through_literals", "geo_best_hubs10"])]
        k = k.groupby(["config", "protocol"])["macro_f1"].mean().unstack("protocol").reset_index().rename(columns={"config": "name"})
        ks.append(k.assign(dataset=ds, name="Team M4: " + k["name"]))
    d = pd.concat([pd.concat(ks), mine])
    label = {"words1": "Words TF-IDF", "words2": "Words TF-IDF", "neigh2": "Neighbourhood bag", "grid": "Grid cells",
             "geoctx_k10": "Geo-context text", "S_words2+grid": "Stack: words + grid", "S_words2+geoctx_k10": "Stack: words + geo-context",
             "S_words1+neigh2+grid": "Stack: words + neigh + grid", "S_words2+neigh2+grid": "Stack: words + neigh + grid",
             "S_words2+geoctx_k10+grid": "Stack: words + geo-context + grid"}
    d["label"] = d["name"].map(label).fillna(d["name"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, ds in zip(axes, ["dmg777k", "bgs"]):
        x = d[d["dataset"] == ds].drop_duplicates("label").sort_values("spatial_blocks")
        y = np.arange(len(x))
        ax.barh(y + 0.2, x["random"], 0.4, color="#9aa5b1", label="random folds")
        ax.barh(y - 0.2, x["spatial_blocks"], 0.4, color="#b85450", label="spatial blocks (unseen regions)")
        for yi, a, b in zip(y, x["random"], x["spatial_blocks"]):
            ax.text(b + 0.005, yi - 0.2, f"{b:.3f}", va="center", fontsize=7)
        ax.set_yticks(y, x["label"], fontsize=8)
        ax.set(title=f"{NAMES[ds]}: random vs spatial-block CV", xlabel="macro F1", xlim=(0, 1.05))
        ax.grid(axis="x", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.1, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "spatial_cv.png", dpi=130, bbox_inches="tight")


def ablation():
    log = pd.read_json(RESULTS / "log.jsonl", lines=True).drop_duplicates(["dataset", "name"], keep="last").set_index(["dataset", "name"])["macro_f1"]
    rows = [("dmg777k", "A_words_h1", "all literal text"), ("dmg777k", "D_text_only_description", "description only"),
            ("dmg777k", "D_text_no_description", "all but description"), ("dmg777k", "D_text_address_only", "address only"),
            ("dmg777k", "D_text_names_only", "names only"),
            ("bgs", "A_words_h1", "all literal text (1 hop)"), ("bgs", "A_words_h2", "all literal text (2 hops)"),
            ("bgs", "D_text_only_lithdesc", "lithology description only"), ("bgs", "D_text_no_lithdesc", "all but lithology description"),
            ("bgs", "D_text_labels_only", "labels (names) only")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    for ax, ds in zip(axes, ["dmg777k", "bgs"]):
        r = [(lab, log.get((d, n), np.nan)) for d, n, lab in rows if d == ds]
        ax.barh(range(len(r)), [v for _, v in r], color=COL["text"])
        for i, (_, v) in enumerate(r):
            ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
        ax.set_yticks(range(len(r)), [l for l, _ in r], fontsize=8)
        ax.invert_yaxis()
        ax.set(title=f"{NAMES[ds]}: which literals carry the signal (TF-IDF + LR)", xlabel="validation macro F1", xlim=(0, 1.05))
    fig.tight_layout()
    fig.savefig(FIG / "text_ablation.png", dpi=130)


def main():
    FIG.mkdir(exist_ok=True)
    split_shift()
    ablation()
    spatial()
    if (RESULTS / "final.csv").exists():
        overview()


if __name__ == "__main__":
    main()
