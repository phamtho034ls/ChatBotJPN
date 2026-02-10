from pathlib import Path
import re
import sys
from src.ingestion.loaders.ocr_pdf import ocr_pdf

# add project root (thư mục chứa src/) vào sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ocr_pdf import ocr_pdf  # nếu ocr_pdf.py nằm cùng thư mục với pipeline.py
# Nếu ocr_pdf.py nằm ở chỗ khác, đổi dòng import cho đúng đường dẫn file.

pdf = Path(r"data\raw\docs\Nihongo_Challenge_Kanji_N4.N5.pdf")

text = ocr_pdf(
    pdf,
    langs="jpn+eng",
    dpi=300,
    tesseract_cmd=r"C:/Program Files/Tesseract-OCR/tesseract.exe",
)

jp = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]", text)
print("text_len:", len(text))
print("jp_chars:", len(jp))
print("jp_ratio:", (len(jp) / len(text)) if text else 0.0)
print("\n--- SAMPLE ---\n")
print(text[:800])