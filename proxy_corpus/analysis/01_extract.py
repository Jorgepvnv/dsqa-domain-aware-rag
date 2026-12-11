"""
Paso 1 — Extracción de texto de todos los PDFs del corpus, cacheada en disco.

Dos extractores:
  * Docling con las MISMAS opciones que 02_rag/main.py (sin OCR, sin tablas):
    es lo que el RAG baseline ve realmente.
  * PyMuPDF (rápido, texto plano): referencia para medir cuánto pierde/gana
    Docling por documento.

Uso:  python 01_extract.py [--only-pymupdf]
Reanudable: salta los PDFs ya extraídos.
"""

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
PDF_DIR = HERE.parent / "pdfs"
CACHE = HERE / "cache"
MD_DIR = CACHE / "docling_md"
TXT_DIR = CACHE / "pymupdf_txt"
META = CACHE / "extract_meta.jsonl"


def pymupdf_extract(pdf: Path) -> dict:
    import fitz

    out = TXT_DIR / (pdf.stem + ".txt")
    doc = fitz.open(pdf)
    pages = [p.get_text() for p in doc]
    meta = {
        "file": pdf.name,
        "pages": len(pages),
        "size_mb": round(pdf.stat().st_size / 1e6, 2),
        "pdf_title": (doc.metadata or {}).get("title", ""),
        "n_images": sum(len(p.get_images()) for p in doc),
        "pymupdf_chars": sum(len(t) for t in pages),
        "empty_pages": sum(1 for t in pages if len(t.strip()) < 50),
    }
    out.write_text("\n\f\n".join(pages), encoding="utf-8")
    return meta


def main():
    only_pymupdf = "--only-pymupdf" in sys.argv
    MD_DIR.mkdir(parents=True, exist_ok=True)
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PDF_DIR.glob("*.pdf"))

    metas = {}
    if META.exists():
        for line in META.read_text(encoding="utf-8").splitlines():
            m = json.loads(line)
            metas[m["file"]] = m

    for pdf in pdfs:
        if pdf.name not in metas:
            try:
                metas[pdf.name] = pymupdf_extract(pdf)
            except Exception as e:
                metas[pdf.name] = {"file": pdf.name, "pymupdf_error": str(e)}
    META.write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in metas.values()), encoding="utf-8")
    print(f"[pymupdf] {len(metas)} PDFs")
    if only_pymupdf:
        return

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions(do_ocr=False, do_table_structure=False)
    conv = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    timings = {}
    tfile = CACHE / "docling_timings.json"
    if tfile.exists():
        timings = json.loads(tfile.read_text())
    for i, pdf in enumerate(pdfs, 1):
        out = MD_DIR / (pdf.stem + ".md")
        if out.exists():
            continue
        t0 = time.time()
        try:
            md = conv.convert(str(pdf)).document.export_to_markdown()
            out.write_text(md, encoding="utf-8")
            timings[pdf.name] = round(time.time() - t0, 1)
        except Exception as e:
            timings[pdf.name] = f"ERROR: {e}"
        tfile.write_text(json.dumps(timings, indent=1))
        print(f"[docling {i}/{len(pdfs)}] {pdf.name}: {timings[pdf.name]}", flush=True)


if __name__ == "__main__":
    main()
