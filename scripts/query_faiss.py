from __future__ import annotations
import os
import numpy as np
import pandas as pd
import faiss
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()  # loads .env in current working directory

CHUNKS_PATH = os.getenv("CHUNKS_PARQUET", "artifacts/chunks.parquet")
FAISS_INDEX = os.getenv("FAISS_INDEX", "artifacts/index.faiss")

MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
TOPK = int(os.getenv("TOPK", "5"))

def main():
    df = pd.read_parquet(CHUNKS_PATH)
    index = faiss.read_index(FAISS_INDEX)

    q = input("Query: ").strip()
    client = OpenAI()
    emb = client.embeddings.create(model=MODEL, input=q).data[0].embedding
    xq = np.asarray([emb], dtype=np.float32)
    faiss.normalize_L2(xq)

    scores, idx = index.search(xq, TOPK)
    for rank, (s, i) in enumerate(zip(scores[0], idx[0]), start=1):
        row = df.iloc[int(i)]
        snippet = row["text"][:240].replace("\n", " ")
        print(f"\n#{rank} score={float(s):.4f}")
        print(f"source={row['source_path']}")
        print(f"doc_id={row['doc_id']} chunk={row['chunk_index']}")
        print(f"snippet={snippet}...")
        
if __name__ == "__main__":
    main()