from __future__ import annotations
import os, uuid
import pandas as pd

IN_PATH = os.getenv("DOCS_PARQUET", "data/processed/documents.parquet")
OUT_PATH = os.getenv("CHUNKS_PARQUET", "artifacts/chunks.parquet")

CHUNK_CHARS = int(os.getenv("CHUNK_CHARS", "2500"))
OVERLAP_CHARS = int(os.getenv("OVERLAP_CHARS", "250"))

MIN_TEXT_LEN = int(os.getenv("MIN_TEXT_LEN", "200"))

def chunk_text(s: str, chunk_chars: int, overlap_chars: int):
    s = (s or "").strip()
    if not s:
        return
    n = len(s)
    step = max(1, chunk_chars - overlap_chars)
    i = 0
    k = 0
    while i < n:
        j = min(n, i + chunk_chars)
        yield k, i, j, s[i:j]
        k += 1
        if j == n:
            break
        i += step

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df = pd.read_parquet(IN_PATH)

    # basic clean/filter
    df["text"] = df["text"].fillna("").astype(str).str.replace("\x00", " ", regex=False).str.strip()
    df = df[df["text"].str.len() >= MIN_TEXT_LEN].copy()

    rows = []
    for r in df.itertuples(index=False):
        for chunk_index, a, b, t in chunk_text(r.text, CHUNK_CHARS, OVERLAP_CHARS):
            rows.append({
                "chunk_id": str(uuid.uuid4()),
                "doc_id": r.doc_id,
                "source_path": r.source_path,
                "ext": r.ext,
                "page_count": int(r.page_count),
                "used_ocr": bool(r.used_ocr),
                "text_len": int(r.text_len),
                "chunk_index": int(chunk_index),
                "char_start": int(a),
                "char_end": int(b),
                "text": t,
            })

    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PATH, index=False)
    print(f"Wrote {len(out)} chunks -> {OUT_PATH}")

if __name__ == "__main__":
    main()