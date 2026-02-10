from __future__ import annotations
import os
import numpy as np
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # loads .env from current working directory

CHUNKS_PATH = os.getenv("CHUNKS_PARQUET", "artifacts/chunks.parquet")
OUT_NPY = os.getenv("EMB_NPY", "artifacts/embeddings.npy")

MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
BATCH = int(os.getenv("EMBED_BATCH", "128"))

def main():
    os.makedirs(os.path.dirname(OUT_NPY), exist_ok=True)
    df = pd.read_parquet(CHUNKS_PATH)
    texts = df["text"].astype(str).tolist()

    client = OpenAI()

    vecs = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i:i+BATCH]
        resp = client.embeddings.create(model=MODEL, input=batch)
        vecs.extend([d.embedding for d in resp.data])

    X = np.asarray(vecs, dtype=np.float32)
    np.save(OUT_NPY, X)
    print("embeddings:", X.shape, "->", OUT_NPY)

if __name__ == "__main__":
    main()