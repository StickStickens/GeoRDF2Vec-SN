"""Track A: walk-free features. Fast screening of what carries the class signal."""
import sys, time
import numpy as np, scipy.sparse as sp
from research.common import validate, log, logistic
from research import features as F

lin = lambda C: logistic(C, scale=False)
for ds in sys.argv[1:] or ["dmg777k", "bgs"]:
    for hops in (1, 2):
        t = time.time(); X, n = F.neighbourhood(ds, hops)
        log(ds, f"A_neigh_h{hops}", validate(ds, X, make=lin, grid=[0.1, 1, 10, 100]), dims=X.shape[1], secs=round(time.time() - t))
    for hops in (1, 2):
        X, n = F.words(ds, hops)
        log(ds, f"A_words_h{hops}", validate(ds, X, make=lin, grid=[0.1, 1, 10, 100]), dims=X.shape[1])
    X, n = F.words(ds, 2, char=True)
    log(ds, "A_chars_h2", validate(ds, X, make=lin, grid=[0.1, 1, 10, 100]), dims=X.shape[1])
    N, _ = F.neighbourhood(ds, 2); W, _ = F.words(ds, 2)
    log(ds, "A_neigh_h2+words_h2", validate(ds, sp.hstack([N, W]).tocsr(), make=lin, grid=[0.1, 1, 10, 100]))
