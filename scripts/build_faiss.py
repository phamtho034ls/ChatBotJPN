from __future__ import annotations
import os
import numpy as np
import faiss

EMB_NPY = os.getenv("EMB_NPY", "artifacts/embeddings.npy")
OUT_FAISS = os.getenv("FAISS_INDEX", "artifacts/index.faiss")

def main():
    os.makedirs(os.path.dirname(OUT_FAISS), exist_ok=True)
    X = np.load(EMB_NPY).astype("float32")
    faiss.normalize_L2(X)  # cosine via inner product

    d = X.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(X)

    faiss.write_index(index, OUT_FAISS)
    print(f"FAISS index: ntotal={index.ntotal}, dim={d} -> {OUT_FAISS}")

if __name__ == "__main__":
    main()