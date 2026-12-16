"""OCR text extraction and searchable PDF export via Tesseract."""
import io
import shutil
from pathlib import Path

import cv2
from PIL import Image


class OCRUnavailableError(RuntimeError):
    """Raised when Tesseract OCR or pytesseract is not available."""


def _require_pytesseract():
    try:
        import pytesseract
    except ImportError as exc:
        raise OCRUnavailableError(
            "pytesseract is not installed. Run: pip install pytesseract"
        ) from exc
    if shutil.which("tesseract") is None:
        raise OCRUnavailableError(
            "Tesseract binary not found on PATH. Install tesseract-ocr "
            "(e.g. `sudo apt install tesseract-ocr` or `brew install tesseract`)."
        )
    return pytesseract


def is_ocr_available():
    """Return True if both pytesseract and the tesseract binary are usable."""
    try:
        _require_pytesseract()
        return True
    except OCRUnavailableError:
        return False


def _to_pil_rgb(image):
    if image is None or image.size == 0:
        raise ValueError("Cannot run OCR on an empty image.")
    if image.ndim == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    return Image.fromarray(image).convert("RGB")


def extract_text(image, lang="eng", config=""):
    """Extract text from a single BGR or grayscale page image."""
    pytesseract = _require_pytesseract()
    text = pytesseract.image_to_string(_to_pil_rgb(image), lang=lang, config=config)
    return text.strip()


def page_to_searchable_pdf_bytes(image, lang="eng", config=""):
    """Render a single page image as a searchable PDF with an embedded text layer."""
    pytesseract = _require_pytesseract()
    return pytesseract.image_to_pdf_or_hocr(
        _to_pil_rgb(image), lang=lang, config=config, extension="pdf"
    )


def export_searchable_pdf(images, output_path, lang="eng", config=""):
    """Combine multiple page images into one multi-page searchable PDF."""
    if not images:
        raise ValueError("No images provided for searchable PDF export.")
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError as exc:
        raise OCRUnavailableError(
            "pypdf is not installed. Run: pip install pypdf"
        ) from exc

    writer = PdfWriter()
    for image in images:
        pdf_bytes = page_to_searchable_pdf_bytes(image, lang=lang, config=config)
        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in reader.pages:
            writer.add_page(page)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


def export_text_document(images, output_path, fmt="md", lang="eng", config=""):
    """Extract text from `images` and save as Markdown ('md') or plain text ('txt').

    Returns `(path, texts)`.
    """
    if fmt not in ("md", "txt"):
        raise ValueError(f"Unsupported text format: {fmt!r} (expected 'md' or 'txt')")
    if not images:
        raise ValueError("No images provided for OCR export.")

    texts = [extract_text(img, lang=lang, config=config) for img in images]
    sections = []
    for idx, text in enumerate(texts, start=1):
        header = f"## Page {idx}" if fmt == "md" else f"=== Page {idx} ==="
        sections.append(f"{header}\n\n{text}" if text else f"{header}\n")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    return path, texts
