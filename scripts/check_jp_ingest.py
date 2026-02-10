from pathlib import Path
import importlib.util
import re

PDF = Path(r"data\raw\docs\Nihongo_Challenge_Kanji_N4.N5.pdf")
OCR_PY = Path(r"src\ingestion\loaders\ocr_pdf.py") # <-- SỬA CHO ĐÚNG

spec = importlib.util.spec_from_file_location("ocr_pdf_mod", OCR_PY)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

text = mod.ocr_pdf(
    PDF,
    langs="jpn",
    dpi=300,
    tesseract_cmd=r"C:/Program Files/Tesseract-OCR/tesseract.exe",
)

jp = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", text)
print("text_len:", len(text))
print("jp_chars:", len(jp))
print("jp_ratio:", (len(jp) / len(text)) if text else 0.0)
print(text[:500])