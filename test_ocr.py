from pathlib import Path
from src.ingestion.loaders.ocr_pdf import ocr_pdf

pdf = Path("data/raw/docs/Nihongo_Challenge_Kanji_N4.N5.pdf")
text = ocr_pdf(
    pdf,
    langs="jpn",
    dpi=300,
    tesseract_cmd=r"C:/Program Files/Tesseract-OCR/tesseract.exe",
    tessdata_dir=r"C:\PROGRA~1\TESSER~1\tessdata",
    psm=6,
    oem=1,
)
print("text_len=", len(text))
print(text[:800])
