"""Tests for Tesseract OCR text extraction and searchable PDF export."""
import cv2
import numpy
from pypdf import PdfReader
import pytest

from ocr import (export_searchable_pdf, export_text_document, extract_text,
                 is_ocr_available)

pytestmark = pytest.mark.skipif(not is_ocr_available(), reason="Tesseract OCR not installed")


def make_ocr_page(lines):
    img = numpy.full((400, 900, 3), 255, dtype=numpy.uint8)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (40, 120 + i * 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 0), 4, cv2.LINE_AA)
    return img


def test_extract_text_reads_rendered_page():
    page = make_ocr_page(["BOOK SCANNER", "HELLO WORLD"])
    text = extract_text(page)
    assert "BOOK" in text.upper()
    assert "SCANNER" in text.upper()
    assert "HELLO" in text.upper()


def test_export_text_document_md_and_txt(tmp_path):
    pages = [
        make_ocr_page(["CHAPTER ONE"]),
        make_ocr_page(["CHAPTER TWO"]),
    ]

    md_path, md_texts = export_text_document(pages, tmp_path / "book.md", fmt="md")
    assert md_path.exists()
    md_content = md_path.read_text(encoding="utf-8")
    assert "## Page 1" in md_content and "## Page 2" in md_content
    assert "CHAPTER" in md_content.upper()
    assert len(md_texts) == 2

    txt_path, _ = export_text_document(pages, tmp_path / "book.txt", fmt="txt")
    assert txt_path.exists()
    txt_content = txt_path.read_text(encoding="utf-8")
    assert "=== Page 1 ===" in txt_content and "=== Page 2 ===" in txt_content


def test_export_searchable_pdf_embeds_extractable_text(tmp_path):
    pages = [
        make_ocr_page(["FIRST PAGE ALPHA"]),
        make_ocr_page(["SECOND PAGE BETA"]),
    ]
    pdf_path = export_searchable_pdf(pages, tmp_path / "searchable.pdf")
    assert pdf_path.exists()

    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 2
    p1_text = (reader.pages[0].extract_text() or "").upper()
    p2_text = (reader.pages[1].extract_text() or "").upper()
    assert "FIRST" in p1_text or "ALPHA" in p1_text
    assert "SECOND" in p2_text or "BETA" in p2_text
