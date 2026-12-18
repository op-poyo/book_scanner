"""End-to-end headless CLI tests for scanner.py on images, folders, and video."""
import cv2
import numpy
from pypdf import PdfReader

from ocr import is_ocr_available
import scanner


def make_book_frame(text="CHAPTER ONE", width=800, height=600):
    frame = numpy.full((height, width, 3), 25, dtype=numpy.uint8)
    cv2.rectangle(frame, (120, 70), (680, 530), (245, 245, 245), -1)
    cv2.putText(frame, text, (170, 320),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (15, 15, 15), 4, cv2.LINE_AA)
    return frame


def make_realistic_doc_frame(title="DOCALIGNER", width=800, height=600):
    rng = numpy.random.default_rng(42)
    frame = rng.integers(30, 65, (height, width, 3), dtype=numpy.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    pts = numpy.array([[150, 80], [640, 100], [660, 520], [130, 500]], dtype=numpy.int32)
    cv2.fillConvexPoly(frame, pts, (240, 238, 232))
    cv2.putText(frame, title, (200, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (20, 20, 20), 3, cv2.LINE_AA)
    for i in range(6):
        cv2.putText(frame, f"Paragraph line {i + 1}: sample book text for scanning",
                    (185, 220 + i * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return frame


def make_split_spread_frame(left_text="LEFT", right_text="RIGHT", width=960, height=540):
    rng = numpy.random.default_rng(7)
    frame = rng.integers(25, 55, (height, width, 3), dtype=numpy.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    # Open book spread: two pages side-by-side with a thin shadowed spine.
    cv2.rectangle(frame, (70, 55), (890, 485), (170, 165, 155), -1)
    cv2.rectangle(frame, (82, 65), (474, 475), (242, 240, 234), -1)
    cv2.rectangle(frame, (486, 65), (878, 475), (242, 240, 234), -1)
    cv2.putText(frame, left_text, (130, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(frame, right_text, (540, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3, cv2.LINE_AA)
    for i in range(5):
        cv2.putText(frame, f"Left page line {i + 1} text content", (110, 220 + i * 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(frame, f"Right page line {i + 1} text content", (515, 220 + i * 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    return frame


def test_cli_batch_folder_classical_pdf_and_ocr(tmp_path):
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    cv2.imwrite(str(in_dir / "01.png"), make_book_frame("ALPHA PAGE"))
    cv2.imwrite(str(in_dir / "02.png"), make_book_frame("BETA PAGE"))

    out_dir = tmp_path / "out"
    args = [
        "--input", str(in_dir),
        "--detector", "classical",
        "--enhance", "clean",
        "--output", str(out_dir),
        "--pdf",
    ]
    if is_ocr_available():
        args += ["--ocr", "md"]

    assert scanner.main(args) == 0
    pngs = sorted(out_dir.glob("page_*.png"))
    assert len(pngs) == 2

    pdf = out_dir / "scan.pdf"
    assert pdf.exists()
    assert len(PdfReader(str(pdf)).pages) == 2

    if is_ocr_available():
        md = (out_dir / "scan.md").read_text(encoding="utf-8").upper()
        assert "ALPHA" in md and "BETA" in md


def test_cli_split_mode_searchable_pdf(tmp_path):
    img_path = tmp_path / "spread.png"
    cv2.imwrite(str(img_path), make_split_spread_frame("LEFT", "RIGHT"))
    out_dir = tmp_path / "split_out"

    args = [
        "--input", str(img_path),
        "--mode", "split",
        "--detector", "classical",
        "--enhance", "bw",
        "--output", str(out_dir),
        "--searchable-pdf" if is_ocr_available() else "--pdf",
    ]
    assert scanner.main(args) == 0
    pngs = sorted(out_dir.glob("page_*.png"))
    assert len(pngs) == 2
    reader = PdfReader(str(out_dir / "scan.pdf"))
    assert len(reader.pages) == 2


def test_cli_headless_video_auto_captures_two_pages(tmp_path):
    video_path = tmp_path / "book.avi"
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (800, 600))
    assert writer.isOpened()

    page1 = make_book_frame("FIRST PAGE")
    blank = numpy.full((600, 800, 3), 25, dtype=numpy.uint8)
    page2 = make_book_frame("SECOND PAGE")
    # Hold page 1, brief page-turn gap, hold page 2.
    for _ in range(8):
        writer.write(page1)
    for _ in range(6):
        writer.write(blank)
    for _ in range(8):
        writer.write(page2)
    writer.release()

    out_dir = tmp_path / "vid_out"
    args = [
        "--input", str(video_path),
        "--headless",
        "--detector", "classical",
        "--stable-frames", "4",
        "--enhance", "clean",
        "--output", str(out_dir),
        "--pdf",
    ]
    if is_ocr_available():
        args += ["--ocr", "txt"]

    assert scanner.main(args) == 0
    pngs = sorted(out_dir.glob("page_*.png"))
    assert len(pngs) == 2
    assert len(PdfReader(str(out_dir / "scan.pdf")).pages) == 2


def test_cli_docaligner_single_image(tmp_path):
    img_path = tmp_path / "doc.png"
    cv2.imwrite(str(img_path), make_realistic_doc_frame("DOCALIGNER"))
    out_dir = tmp_path / "doc_out"

    rc = scanner.main([
        "--input", str(img_path),
        "--detector", "docaligner",
        "--enhance", "clean",
        "--output", str(out_dir),
        "--pdf",
    ])
    assert rc == 0
    assert len(list(out_dir.glob("page_*.png"))) == 1
    assert (out_dir / "scan.pdf").exists()
