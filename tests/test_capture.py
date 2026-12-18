"""Tests for StabilityMonitor (auto-capture & page turns) and ScanSession."""
import cv2
import numpy
from pypdf import PdfReader
import pytest

from capture import ScanSession, StabilityMonitor


def make_text_page(text, bg=245):
    img = numpy.full((300, 400, 3), bg, dtype=numpy.uint8)
    cv2.putText(img, text, (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (10, 10, 10), 5)
    return img


def test_stability_monitor_triggers_once_then_waits_for_page_turn():
    monitor = StabilityMonitor(stable_frames=4, max_jitter_ratio=0.02, page_change_threshold=0.04)
    quad = numpy.array([[50, 50], [350, 50], [350, 250], [50, 250]], dtype=numpy.float32)
    page1 = make_text_page("PAGE ONE")
    page2 = make_text_page("ZZZZZZZZ", bg=200)

    # First 3 frames build stability; 4th triggers capture.
    assert not monitor.update([quad], [page1])
    assert not monitor.update([quad + 0.5], [page1])
    assert not monitor.update([quad + 0.5], [page1])
    assert monitor.update([quad + 0.5], [page1])

    # Staying on the same page should NOT re-trigger.
    for _ in range(10):
        assert not monitor.update([quad], [page1])

    # Turning to a visually distinct page should trigger again after 4 stable frames.
    triggers = [monitor.update([quad], [page2]) for _ in range(4)]
    assert triggers == [False, False, False, True]


def test_stability_monitor_resets_after_misses():
    monitor = StabilityMonitor(stable_frames=2, reset_after_misses=3)
    quad = numpy.array([[50, 50], [350, 50], [350, 250], [50, 250]], dtype=numpy.float32)
    page1 = make_text_page("SAME PAGE")

    assert not monitor.update([quad], [page1])
    assert monitor.update([quad], [page1])

    # Lose detection for 3 frames -> clears captured lock.
    for _ in range(3):
        assert not monitor.update([None], [None])

    assert not monitor.update([quad], [page1])
    assert monitor.update([quad], [page1])


def test_stability_monitor_mark_captured_blocks_duplicate():
    monitor = StabilityMonitor(stable_frames=2)
    quad = numpy.array([[50, 50], [350, 50], [350, 250], [50, 250]], dtype=numpy.float32)
    page1 = make_text_page("MANUAL")
    monitor.mark_captured([page1])
    for _ in range(5):
        assert not monitor.update([quad], [page1])


def test_scan_session_save_undo_and_export_pdf(tmp_path):
    session = ScanSession(output_dir=tmp_path / "out")
    p1 = session.add_page(make_text_page("ONE"), label="left")
    p2 = session.add_page(make_text_page("TWO"), label="right")
    p3 = session.add_page(make_text_page("THREE"), label="page")

    assert len(session.pages) == 3
    assert p1.path.exists() and p2.path.exists() and p3.path.exists()

    removed = session.undo_last(1)
    assert len(removed) == 1
    assert not p3.path.exists()
    assert len(session.pages) == 2

    pdf_path = session.export_pdf()
    assert pdf_path.exists()
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) == 2


def test_scan_session_export_empty_raises(tmp_path):
    session = ScanSession(output_dir=tmp_path / "empty")
    with pytest.raises(ValueError):
        session.export_pdf()
    with pytest.raises(ValueError):
        session.export_text()
