"""Which literals carry the class signal: TF-IDF words of chosen predicates only (1 hop), plus all text at 1 and 2 hops."""
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from research.common import validate, log, logistic, labels, triples
from research.embed import STRING_KIND, literal_text
from research import blocks as B

lin = lambda C: logistic(C, scale=False)

def texts(ds, keep):
    lab = labels(ds); row = pd.Series(np.arange(len(lab)), index=lab.node); t = triples(ds)
    s = t[t.subject.isin(row.index) & t.object_kind.str.match(STRING_KIND) & t.predicate.map(keep)]
    return pd.Series(s.object.map(literal_text).to_numpy(), index=row[s.subject].to_numpy()).groupby(level=0).agg(" ".join).reindex(range(len(lab)), fill_value="")

def run(ds, name, keep):
    X = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{2,}\b", min_df=2, sublinear_tf=True).fit_transform(texts(ds, keep))
    log(ds, name, validate(ds, X, make=lin, grid=[0.1, 1, 10, 100], repeats=3))

for ds in ["dmg777k", "bgs"]:
    for h in (1, 2):
        log(ds, f"A_words_h{h}", validate(ds, B.block(ds, f"words{h}"), make=lin, grid=[0.1, 1, 10, 100], repeats=3))
run("dmg777k", "D_text_only_description", lambda p: p.endswith("description"))
run("dmg777k", "D_text_no_description", lambda p: not p.endswith("description"))
run("dmg777k", "D_text_address_only", lambda p: "address" in p or "postal" in p)
run("dmg777k", "D_text_names_only", lambda p: p.endswith("name") or p.endswith("Name"))
run("bgs", "D_text_only_lithdesc", lambda p: "LithologyDescription" in p)
run("bgs", "D_text_no_lithdesc", lambda p: "LithologyDescription" not in p)
run("bgs", "D_text_labels_only", lambda p: p.endswith("label") or p.endswith("Label"))
