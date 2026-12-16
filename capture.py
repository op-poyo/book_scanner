"""Manual/auto page capture, stability + page-turn detection, and PDF export."""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy
from PIL import Image


def page_fingerprint(image, size=48):
    """Compact illumination-robust thumbnail used to detect page turns."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0).astype(numpy.float32) / 255.0
    return blurred


def fingerprint_distance(fp_a, fp_b):
    """Mean absolute difference between two fingerprints (or lists of fingerprints)."""
    if fp_a is None or fp_b is None:
        return 1.0
    if len(fp_a) != len(fp_b):
        return 1.0
    return float(numpy.mean([numpy.mean(numpy.abs(a - b)) for a, b in zip(fp_a, fp_b)]))


def _quads_are_stable(curr_quads, prev_quads, max_jitter_ratio):
    if prev_quads is None or len(curr_quads) != len(prev_quads):
        return False
    for curr, prev in zip(curr_quads, prev_quads):
        diag = float(numpy.linalg.norm(prev.max(axis=0) - prev.min(axis=0)))
        if diag < 1e-3:
            return False
        max_move = float(numpy.max(numpy.linalg.norm(curr - prev, axis=1)))
        if max_move > max_jitter_ratio * diag:
            return False
    return True


class StabilityMonitor:
    """Triggers auto-capture once detected page corners stay still, then waits for a page turn."""

    def __init__(self, stable_frames=12, max_jitter_ratio=0.015,
                 page_change_threshold=0.06, reset_after_misses=5):
        self.stable_frames = max(1, int(stable_frames))
        self.max_jitter_ratio = float(max_jitter_ratio)
        self.page_change_threshold = float(page_change_threshold)
        self.reset_after_misses = max(1, int(reset_after_misses))
        self.reset()

    def reset(self):
        self.stable_count = 0
        self.prev_quads = None
        self.last_captured_fp = None
        self.missed_frames = 0

    @property
    def progress(self):
        """Fraction [0.0, 1.0] toward the next auto-capture trigger."""
        return min(1.0, self.stable_count / self.stable_frames)

    def mark_captured(self, warped_pages):
        """Record a manual capture so auto-capture waits for the page to change."""
        valid = [img for img in warped_pages if img is not None and img.size > 0]
        if valid:
            self.last_captured_fp = [page_fingerprint(img) for img in valid]
        self.stable_count = 0

    def update(self, quads, warped_pages):
        """Advance stability tracking with this frame's quads and warped pages.

        Returns True on the exact frame an auto-capture should fire.
        """
        pairs = [
            (numpy.asarray(q, dtype=numpy.float32).reshape(4, 2), img)
            for q, img in zip(quads, warped_pages)
            if q is not None and len(q) == 4 and img is not None and img.size > 0
        ]
        if not pairs:
            self.stable_count = 0
            self.prev_quads = None
            self.missed_frames += 1
            if self.missed_frames >= self.reset_after_misses:
                self.last_captured_fp = None
            return False

        self.missed_frames = 0
        curr_quads = [q for q, _ in pairs]
        curr_fp = [page_fingerprint(img) for _, img in pairs]

        if self.last_captured_fp is not None:
            if fingerprint_distance(curr_fp, self.last_captured_fp) < self.page_change_threshold:
                self.stable_count = 0
                self.prev_quads = [q.copy() for q in curr_quads]
                return False
            # Page content changed enough to count as a page turn.
            self.last_captured_fp = None

        if _quads_are_stable(curr_quads, self.prev_quads, self.max_jitter_ratio):
            self.stable_count += 1
        else:
            self.stable_count = 1
        self.prev_quads = [q.copy() for q in curr_quads]

        if self.stable_count >= self.stable_frames:
            self.last_captured_fp = curr_fp
            self.stable_count = 0
            return True
        return False


@dataclass
class CapturedPage:
    index: int
    label: str
    path: Path
    image: numpy.ndarray


class ScanSession:
    """Stores captured pages on disk and exports multi-page PDFs and OCR text."""

    def __init__(self, output_dir=None):
        if output_dir is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path("scans") / f"session_{stamp}"
        self.output_dir = Path(output_dir)
        self.pages: list[CapturedPage] = []

    def ensure_dir(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        return self.output_dir

    def add_page(self, image, label="page"):
        """Save one captured page as a PNG and append it to the session."""
        if image is None or image.size == 0:
            raise ValueError("Cannot capture an empty page image.")
        self.ensure_dir()
        index = len(self.pages) + 1
        safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label) or "page"
        path = self.output_dir / f"page_{index:04d}_{safe_label}.png"
        cv2.imwrite(str(path), image)
        record = CapturedPage(index=index, label=label, path=path, image=image.copy())
        self.pages.append(record)
        return record

    def add_pages(self, labeled_images):
        """Save a list of (label, image_or_None) pairs; returns saved CapturedPage records."""
        saved = []
        for label, image in labeled_images:
            if image is not None and image.size > 0:
                saved.append(self.add_page(image, label=label))
        return saved

    def undo_last(self, count=1):
        """Remove the last `count` captured pages from the session and delete their PNGs."""
        removed = []
        for _ in range(min(count, len(self.pages))):
            record = self.pages.pop()
            if record.path.exists():
                record.path.unlink()
            removed.append(record)
        return removed

    def export_pdf(self, output_path=None, searchable=False, ocr_lang="eng"):
        """Export all captured pages to a multi-page PDF (image-only or OCR searchable)."""
        if not self.pages:
            raise ValueError("No captured pages to export.")
        self.ensure_dir()
        path = Path(output_path) if output_path is not None else self.output_dir / "scan.pdf"
        path.parent.mkdir(parents=True, exist_ok=True)

        if searchable:
            from ocr import export_searchable_pdf
            return export_searchable_pdf([p.image for p in self.pages], path, lang=ocr_lang)

        pil_images = []
        for page in self.pages:
            img = page.image
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
            pil_images.append(Image.fromarray(rgb).convert("RGB"))
        pil_images[0].save(
            str(path), "PDF", resolution=150.0, save_all=True, append_images=pil_images[1:]
        )
        return path

    def export_text(self, output_path=None, fmt="md", ocr_lang="eng"):
        """Run OCR across all captured pages and write a .md or .txt file."""
        if not self.pages:
            raise ValueError("No captured pages to OCR.")
        self.ensure_dir()
        ext = "md" if fmt == "md" else "txt"
        path = Path(output_path) if output_path is not None else self.output_dir / f"scan.{ext}"
        from ocr import export_text_document
        return export_text_document([p.image for p in self.pages], path, fmt=fmt, lang=ocr_lang)
