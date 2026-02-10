from __future__ import annotations
from pathlib import Path
from docx import Document


def load_docx(path: Path) -> str:
   
    doc = Document(str(path))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs).strip()