from __future__ import annotations

from pathlib import Path
import io

import fitz  # PyMuPDF
import pytesseract
from PIL import Image


def ocr_pdf(
    path: Path,
    langs: str = "jpn",
    dpi: int = 300,
    tesseract_cmd: str | None = None,
    tessdata_dir: str | None = None,
    psm: int = 6,
    oem: int = 1,
) -> str:
    """
    OCR PDF by rendering each page to an image then running Tesseract.

    - dpi: controls render resolution (converted to a scale matrix)
    - langs: e.g. "jpn" or "jpn+eng"
    """
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    # 72 PDF points per inch => scale = dpi/72
    scale = max(dpi, 72) / 72.0
    mat = fitz.Matrix(scale, scale)

    config_parts: list[str] = [f"--oem {int(oem)}", f"--psm {int(psm)}"]
    if tessdata_dir:
        tessdata_dir = str(Path(tessdata_dir))  # chuẩn hoá
        config_parts.insert(0, f"--tessdata-dir {tessdata_dir}")
    config = " ".join(config_parts)

    doc = fitz.open(str(path))
    out: list[str] = []

    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        txt = pytesseract.image_to_string(img, lang=langs, config=config)
        out.append((txt or "").strip())

    return "\n\n".join([t for t in out if t]).strip()