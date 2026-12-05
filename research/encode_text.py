"""Encode node texts with a pretrained multilingual sentence encoder (run in a separate venv with
sentence-transformers and CPU torch; the project environment does not need them).

    <venv>/bin/python research/encode_text.py <model> <short-name>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

torch.set_num_threads(4)
DIR = Path(__file__).resolve().parent / "runs" / "text"
model_name, short = sys.argv[1], sys.argv[2]
prefix = "query: " if "e5" in model_name else ""
model = SentenceTransformer(model_name, device="cpu")
model.max_seq_length = min(model.max_seq_length or 512, 512)
for ds in ["bgs", "dmg777k"]:
    texts = pd.read_parquet(DIR / f"{ds}_texts.parquet")
    for col in ["all", "main"]:
        out = DIR / f"{ds}_{short}_{col}.npy"
        if out.exists():
            continue
        docs = [prefix + (t if t else "-") for t in texts[col]]
        E = model.encode(docs, batch_size=32, show_progress_bar=False, normalize_embeddings=True)
        np.save(out, E.astype(np.float32))
        print(ds, col, E.shape, flush=True)
