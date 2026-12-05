"""Post-hoc diagnostics on dmg777k test (after the methods were fixed on validation): accuracy by text length,
and per-class F1, for the plain text model vs self-training."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from research import blocks as B
from research import features as F
from research import selftrain as ST
from research.common import RESULTS, labels
from research.figures import FIG

CLASS = {"0": "castles,\nestates", "1": "houses,\ntown buildings", "2": "mills", "3": "farms", "4": "churches"}


def main():
    ds = "dmg777k"
    lab = labels(ds)
    y, s = lab["class"].to_numpy(), lab["split"].to_numpy()
    W = B.block(ds, "words1")
    final = B.combine(ds, {"words1": 1, "neigh2": 0.3})
    known, te = np.flatnonzero(s != "test"), np.flatnonzero(s == "test")
    plain = LogisticRegression(C=100, max_iter=3000).fit(W[known], y[known]).predict(W[te])
    self_t, _ = ST.fit_predict(W, final, y, known, te, te, C_text=100, C_final=100)
    length = F.literal_texts(ds, 1).str.len().to_numpy()[te]
    bins = [0, 300, 1000, 3000, 1e9]
    names = ["<300", "300-1k", "1k-3k", ">3k"]
    b = np.digitize(length, bins[1:-1])
    rows = []
    for i, n in enumerate(names):
        m = b == i
        rows.append({"chars": n, "nodes": int(m.sum()), "plain": (plain[m] == y[te][m]).mean(), "self-training": (self_t[m] == y[te][m]).mean()})
    by_len = pd.DataFrame(rows)
    per_class = pd.DataFrame({"class": [CLASS[c] for c in sorted(CLASS)],
                              "plain": f1_score(y[te], plain, average=None, labels=sorted(CLASS)),
                              "self-training": f1_score(y[te], self_t, average=None, labels=sorted(CLASS))})
    by_len.to_csv(RESULTS / "dmg_test_by_length.csv", index=False)
    per_class.to_csv(RESULTS / "dmg_test_per_class.csv", index=False)
    print(by_len.round(3).to_string(), "\n", per_class.round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(by_len))
    ax[0].bar(x - 0.2, by_len["plain"], 0.4, color="#d79b00", label="words TF-IDF")
    ax[0].bar(x + 0.2, by_len["self-training"], 0.4, color="#b85450", label="self-training (+0.3 neighbourhood)")
    ax[0].set_xticks(x, [f"{c}\n({n} nodes)" for c, n in zip(by_len["chars"], by_len["nodes"])])
    ax[0].set(title="dmg777k test: accuracy by length of the monument's text", ylabel="accuracy", ylim=(0.5, 1))
    ax[0].legend(fontsize=8)
    x = np.arange(len(per_class))
    ax[1].bar(x - 0.2, per_class["plain"], 0.4, color="#d79b00")
    ax[1].bar(x + 0.2, per_class["self-training"], 0.4, color="#b85450")
    ax[1].set_xticks(x, per_class["class"], fontsize=8)
    ax[1].set(title="dmg777k test: F1 per class", ylabel="F1", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(FIG / "dmg_selftraining.png", dpi=130)


if __name__ == "__main__":
    main()
