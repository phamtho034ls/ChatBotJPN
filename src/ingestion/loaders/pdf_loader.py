from __future__ import annotations
from pathlib import Path
import fitz  # pymupdf

def extract_pdf_text(path: Path) -> tuple[str, int]:
    doc = fitz.open(str(path))
    pages = []
    for i in range(doc.page_count):
        pages.append(doc.load_page(i).get_text("text"))
    text = "\n".join(pages).strip()
    return text, doc.page_count