from __future__ import annotations

from pathlib import Path
import argparse
import re
import time
import uuid
import logging

import pandas as pd
import yaml

from src.ingestion.loaders.pdf_loader import extract_pdf_text
from src.ingestion.loaders.docx_loader import load_docx
from src.ingestion.loaders.ocr_pdf import ocr_pdf

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Regex for Japanese characters
jp_re = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def jp_ratio(s: str) -> float:
    """Calculate ratio of Japanese characters in text"""
    s = (s or "").strip()
    if not s:
        return 0.0
    return len(jp_re.findall(s)) / len(s)


def load_yaml(p: str | Path) -> dict:
    """Load YAML config file"""
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def iter_files(root: Path):
    """Recursively iterate all files in directory"""
    for p in root.rglob("*"):
        if p.is_file():
            yield p


def main(config_path: str | Path) -> None:
    """
    Main ingestion pipeline
    
    Processes all PDFs and DOCX files in the input directory,
    applies OCR if needed, and saves to parquet.
    """
    cfg = load_yaml(config_path)
    
    # Get paths
    docs_dir = Path(cfg["input"]["docs_dir"])
    out_path = Path(cfg["output"]["processed_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Get config settings
    parsing = cfg.get("parsing", {}) or {}
    min_chars = int(parsing.get("min_text_chars", 200))
    jp_threshold = float(parsing.get("jp_ratio_threshold", 0.01))
    
    ocr_cfg = cfg.get("ocr", {}) or {}
    ocr_enabled = bool(ocr_cfg.get("enabled", False))
    
    logger.info("=" * 70)
    logger.info("Starting Ingestion Pipeline")
    logger.info("=" * 70)
    logger.info(f"Input directory: {docs_dir}")
    logger.info(f"Output path: {out_path}")
    logger.info(f"OCR enabled: {ocr_enabled}")
    logger.info(f"Min chars: {min_chars}, JP threshold: {jp_threshold}")
    logger.info("=" * 70)
    
    rows: list[dict] = []
    processed_count = 0
    error_count = 0

    for p in iter_files(docs_dir):
        ext = p.suffix.lower()
        if ext not in {".pdf", ".docx"}:
            continue
        
        processed_count += 1
        started = time.time()
        
        logger.info(f"\n[{processed_count}] Processing: {p.name}")
        
        meta: dict = {
            "doc_id": str(uuid.uuid4()),
            "source_path": str(p).replace("\\", "/"),
            "filename": p.name,
            "ext": ext,
        }

        text = ""

        try:
            if ext == ".pdf":
                # Extract text using PyMuPDF
                extracted, page_count = extract_pdf_text(p)
                meta["page_count"] = int(page_count)

                extracted = (extracted or "").strip()
                meta["extracted_len"] = len(extracted)
                meta["extracted_jp_ratio"] = round(jp_ratio(extracted), 6)
                
                logger.info(f"  PyMuPDF: {len(extracted)} chars, {page_count} pages, JP ratio: {meta['extracted_jp_ratio']:.3f}")

                # Determine if OCR is needed
                need_ocr = (len(extracted) < min_chars) or (meta["extracted_jp_ratio"] < jp_threshold)

                if need_ocr and ocr_enabled:
                    logger.info(f"  → Running OCR (text too short or low JP ratio)...")
                    text = ocr_pdf(
                        p,
                        langs=str(ocr_cfg.get("langs", "jpn")),
                        dpi=int(ocr_cfg.get("dpi", 300)),
                        tesseract_cmd=ocr_cfg.get("tesseract_cmd"),
                        tessdata_dir=ocr_cfg.get("tessdata_dir"),
                        psm=int(ocr_cfg.get("psm", 6)),
                        oem=int(ocr_cfg.get("oem", 1)),
                    )
                    text = (text or "").strip()
                    meta["used_ocr"] = True
                    meta["ocr_len"] = len(text)
                    meta["ocr_jp_ratio"] = round(jp_ratio(text), 6)
                    logger.info(f"  OCR: {len(text)} chars, JP ratio: {meta['ocr_jp_ratio']:.3f}")
                else:
                    text = extracted
                    meta["used_ocr"] = False
                    if need_ocr and not ocr_enabled:
                        logger.warning(f"  ⚠ OCR needed but disabled in config")

            elif ext == ".docx":
                logger.info(f"  Loading DOCX...")
                text = load_docx(p)
                text = (text or "").strip()
                meta["used_ocr"] = False
                logger.info(f"  DOCX: {len(text)} chars")

        except Exception as e:
            error_count += 1
            logger.error(f"  ✗ Error: {type(e).__name__}: {e}")
            meta["error"] = f"{type(e).__name__}: {e}"
            text = ""

        meta["text_len"] = len(text)
        meta["ingest_secs"] = round(time.time() - started, 3)

        if text:
            rows.append({**meta, "text": text})
            logger.info(f"  ✓ Success ({meta['ingest_secs']}s)")
        else:
            logger.warning(f"  ⊘ Skipped (no text extracted)")

    # Save results
    if rows:
        df = pd.DataFrame(rows)
        df.to_parquet(out_path, index=False)
        
        logger.info("\n" + "=" * 70)
        logger.info("Pipeline Completed!")
        logger.info("=" * 70)
        logger.info(f"✅ Wrote {len(df)} documents → {out_path}")
        logger.info(f"\n📊 Statistics:")
        logger.info(f"  Total processed: {processed_count}")
        logger.info(f"  Successful: {len(df)}")
        logger.info(f"  Errors: {error_count}")
        logger.info(f"  Used OCR: {df['used_ocr'].sum()}")
        logger.info(f"  Total characters: {df['text_len'].sum():,}")
        logger.info(f"  Avg doc length: {df['text_len'].mean():.0f} chars")
        
        # Show breakdown by file type
        logger.info(f"\n📄 By file type:")
        for ext, count in df['ext'].value_counts().items():
            logger.info(f"  {ext}: {count} documents")
        
    else:
        logger.warning("\n⚠️ No documents were processed successfully!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run document ingestion pipeline")
    ap.add_argument("--config", required=True, help="Path to YAML config file")
    args = ap.parse_args()
    main(args.config)