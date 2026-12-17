"""Unified book scanner CLI: live webcam, video file, or image/folder batch scanning.

Features:
  - DocAligner (default) or classical OpenCV page detection
  - Single-page or split two-page spread tracking
  - Scan enhancement (shadow removal, clean document look, B&W binarization)
  - Manual capture (Space / c) and auto-capture on page stability + page turns
  - Multi-page PDF export (image PDF or OCR searchable PDF)
  - OCR text extraction to Markdown (.md) or plain text (.txt)

Interactive keys:
  Space / c   capture current page(s)
  a           toggle auto-capture
  e           cycle scan enhancement (none / clean / bw)
  r           rotate pages 90 deg clockwise
  m           toggle single / split mode
  s           toggle corner smoothing
  v           toggle flattened page preview
  u           undo last capture
  p           export PDF now
  o           run OCR on captured pages now
  0, q, Esc   quit
"""
import argparse
from pathlib import Path
import sys

import cv2
import numpy

from capture import ScanSession, StabilityMonitor
from common import (BLUE, GREEN, draw_quad, open_camera, put_status, read_key,
                    render_pages_panel, warp_page)
from detection import (MODE_SINGLE, MODE_SPLIT, ROUGH_BBOX_REFRESH_INTERVAL,
                       create_detector, detect_in_region, get_page_regions)
from enhancement import (ENHANCE_CLEAN, ENHANCE_MODES, enhance_page,
                         next_enhance_mode, rotate_page)
from ocr import OCRUnavailableError
from tracking import CornerTracker, RoughBox

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
PANEL_WIDTH = 640
MAX_WINDOW_WIDTH = 1400


def is_image_path(path):
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def collect_image_paths(input_path):
    """Return a sorted list of image Paths for a single image file or a directory."""
    path = Path(input_path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and is_image_path(p))
    if path.is_file() and is_image_path(path):
        return [path]
    return []


def detect_frame_pages(frame, detector, mode, trackers, rough_box,
                       frames_since_refresh, refresh_interval=ROUGH_BBOX_REFRESH_INTERVAL):
    """Run single or split detection on one frame and update trackers.

    Returns `(pages, frames_since_refresh)` where `pages` is a list of
    `(label, corners_or_None)`.
    """
    frames_since_refresh += 1
    full_corners = None
    if (mode == MODE_SINGLE or rough_box.box is None
            or frames_since_refresh >= refresh_interval):
        full_corners = detector.detect(frame)
        rough_box.update(full_corners, frame.shape)
        frames_since_refresh = 0

    if mode == MODE_SINGLE:
        page_corners = trackers["full"].update(full_corners)
        return [("page", page_corners)], frames_since_refresh

    (left_crop, left_offset), (right_crop, right_offset) = get_page_regions(
        frame, rough_box.box
    )
    left_raw = detect_in_region(detector, left_crop, left_offset)
    right_raw = detect_in_region(detector, right_crop, right_offset)
    left_corners = trackers["left"].update(left_raw)
    right_corners = trackers["right"].update(right_raw)
    return [("left", left_corners), ("right", right_corners)], frames_since_refresh


def extract_warped_pages(frame, pages, flip=False, enhance_mode=ENHANCE_CLEAN, rotate_turns=0):
    """Warp, rotate, and enhance each detected page in `pages`."""
    results = []
    for label, corners in pages:
        warped = warp_page(frame, corners, flip=flip)
        if warped is not None:
            warped = rotate_page(warped, rotate_turns)
            warped = enhance_page(warped, mode=enhance_mode)
        results.append((label, warped))
    return results


def finalize_exports(session, export_pdf=False, searchable_pdf=False,
                     ocr_fmt=None, ocr_lang="eng"):
    """Run requested PDF and OCR exports at the end of a session."""
    outputs = {}
    if not session.pages:
        return outputs

    if export_pdf or searchable_pdf:
        pdf_path = session.export_pdf(searchable=searchable_pdf, ocr_lang=ocr_lang)
        outputs["pdf"] = pdf_path
        kind = "searchable PDF" if searchable_pdf else "PDF"
        print(f"Exported {kind}: {pdf_path} ({len(session.pages)} page(s))")

    if ocr_fmt:
        text_path, texts = session.export_text(fmt=ocr_fmt, ocr_lang=ocr_lang)
        outputs["ocr"] = text_path
        total_chars = sum(len(t) for t in texts)
        print(f"Exported OCR ({ocr_fmt}): {text_path} ({total_chars} chars)")

    return outputs


def process_image_paths(paths, detector, session, mode=MODE_SINGLE,
                        enhance_mode=ENHANCE_CLEAN, rotate_turns=0):
    """Detect, warp, enhance, and save pages from a list of image files."""
    saved = []
    for img_path in paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"Warning: could not read image {img_path}", file=sys.stderr)
            continue

        trackers = {name: CornerTracker() for name in ("full", "left", "right")}
        for t in trackers.values():
            t.smoothing_enabled = False
        rough_box = RoughBox()
        pages, _ = detect_frame_pages(frame, detector, mode, trackers, rough_box, 1)
        warped = extract_warped_pages(
            frame, pages, flip=False, enhance_mode=enhance_mode, rotate_turns=rotate_turns
        )
        added = session.add_pages(warped)
        if not added:
            print(f"Warning: no page detected in {img_path}", file=sys.stderr)
        else:
            for rec in added:
                print(f"Captured {rec.path} (from {img_path.name})")
            saved.extend(added)
    return saved


def _live_quads(pages, mode, trackers):
    """Return quads only for pages actually detected on this frame (not dropout coasting)."""
    if mode == MODE_SINGLE:
        live = trackers["full"].frames_since_seen == 0
        return [pages[0][1] if live else None]
    left_live = trackers["left"].frames_since_seen == 0
    right_live = trackers["right"].frames_since_seen == 0
    return [
        pages[0][1] if left_live else None,
        pages[1][1] if right_live else None,
    ]


def process_video_headless(video_path, detector, session, mode=MODE_SINGLE,
                           enhance_mode=ENHANCE_CLEAN, stable_frames=8,
                           rotate_turns=0, flip=False):
    """Process a video file headlessly, auto-capturing each stable page."""
    source = cv2.VideoCapture(str(video_path))
    if not source.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    trackers = {name: CornerTracker() for name in ("full", "left", "right")}
    rough_box = RoughBox()
    monitor = StabilityMonitor(stable_frames=stable_frames)
    frames_since_refresh = ROUGH_BBOX_REFRESH_INTERVAL

    try:
        while True:
            has_frame, frame = source.read()
            if not has_frame:
                break
            if flip:
                frame = cv2.flip(frame, 1)

            pages, frames_since_refresh = detect_frame_pages(
                frame, detector, mode, trackers, rough_box, frames_since_refresh
            )
            raw_warped = [warp_page(frame, corners, flip=flip) for _, corners in pages]
            quads = _live_quads(pages, mode, trackers)

            if monitor.update(quads, raw_warped):
                enhanced = [
                    (label, enhance_page(rotate_page(img, rotate_turns), mode=enhance_mode)
                     if img is not None else None)
                    for (label, _), img in zip(pages, raw_warped)
                ]
                added = session.add_pages(enhanced)
                for rec in added:
                    print(f"Auto-captured {rec.path}")
    finally:
        source.release()

    return session.pages


def _draw_stability_bar(display, progress):
    """Draw a compact stability progress bar below the status lines."""
    bar_x, bar_y, bar_w, bar_h = 10, display.shape[0] - 28, 220, 14
    cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
    fill_w = int(bar_w * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        cv2.rectangle(display, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), GREEN, -1)
    cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (255, 255, 255), 1)


def run_interactive(source, detector, session, mode=MODE_SINGLE,
                    enhance_mode=ENHANCE_CLEAN, auto_capture=False,
                    stable_frames=12, rotate_turns=0, flip=True,
                    searchable_pdf=False, ocr_fmt="md", ocr_lang="eng"):
    """Interactive OpenCV window loop for webcam or video playback."""
    smoothing_enabled = True
    show_pages = True
    trackers = {name: CornerTracker() for name in ("full", "left", "right")}
    rough_box = RoughBox()
    monitor = StabilityMonitor(stable_frames=stable_frames)
    frames_since_refresh = ROUGH_BBOX_REFRESH_INTERVAL
    banner_text = ""
    banner_frames = 0

    def reset_tracking():
        nonlocal frames_since_refresh
        for tracker in trackers.values():
            tracker.reset()
            tracker.smoothing_enabled = smoothing_enabled
        rough_box.reset()
        monitor.reset()
        frames_since_refresh = ROUGH_BBOX_REFRESH_INTERVAL

    def set_banner(msg, duration=30):
        nonlocal banner_text, banner_frames
        banner_text = msg
        banner_frames = duration
        print(msg)

    def capture_current(frame, pages, raw_warped, trigger="Captured"):
        enhanced = [
            (label, enhance_page(rotate_page(img, rotate_turns), mode=enhance_mode)
             if img is not None else None)
            for (label, _), img in zip(pages, raw_warped)
        ]
        added = session.add_pages(enhanced)
        if added:
            monitor.mark_captured(raw_warped)
            set_banner(f"{trigger} {len(added)} page(s) (total: {len(session.pages)})")
        else:
            set_banner("No page detected to capture")

    try:
        while True:
            has_frame, frame = source.read()
            if not has_frame:
                break
            if flip:
                frame = cv2.flip(frame, 1)
            display = frame.copy()

            pages, frames_since_refresh = detect_frame_pages(
                frame, detector, mode, trackers, rough_box, frames_since_refresh
            )
            for idx, (_, corners) in enumerate(pages):
                color = GREEN if idx == 0 else BLUE
                draw_quad(display, corners, color, mark_corners=True)

            if rough_box.box is not None:
                x_min, y_min, x_max, y_max = rough_box.box
                cv2.rectangle(display, (x_min, y_min), (x_max, y_max), (255, 255, 255), 2)

            raw_warped = [warp_page(frame, corners, flip=flip) for _, corners in pages]
            if auto_capture:
                quads = _live_quads(pages, mode, trackers)
                if monitor.update(quads, raw_warped):
                    capture_current(frame, pages, raw_warped, trigger="Auto-captured")
                _draw_stability_bar(display, monitor.progress)

            status_lines = [
                f"mode: {mode} [m] | enhance: {enhance_mode} [e] | rot: {(rotate_turns % 4) * 90} [r]",
                f"auto-capture: {'ON' if auto_capture else 'OFF'} [a] | smoothing: {'ON' if smoothing_enabled else 'OFF'} [s]",
                f"captured: {len(session.pages)} | [space/c] snap  [u] undo  [p] pdf  [o] ocr  [v] preview",
            ]
            if banner_frames > 0:
                status_lines.append(banner_text)
                banner_frames -= 1
            put_status(display, status_lines)

            if show_pages:
                panel = render_pages_panel(
                    frame, pages, PANEL_WIDTH, display.shape[0], flip=flip,
                    enhancer=lambda img: enhance_page(rotate_page(img, rotate_turns), mode=enhance_mode),
                )
                display = numpy.hstack([display, panel])

            if display.shape[1] > MAX_WINDOW_WIDTH:
                scale = MAX_WINDOW_WIDTH / display.shape[1]
                display = cv2.resize(display, None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_AREA)
            cv2.imshow("book scanner", display)

            key = read_key()
            if key in ("0", "q", "esc"):
                break
            elif key in (" ", "c"):
                capture_current(frame, pages, raw_warped, trigger="Captured")
            elif key == "a":
                auto_capture = not auto_capture
                monitor.reset()
                set_banner(f"auto-capture: {'ON' if auto_capture else 'OFF'}")
            elif key == "e":
                enhance_mode = next_enhance_mode(enhance_mode)
                set_banner(f"enhance: {enhance_mode}")
            elif key == "r":
                rotate_turns = (rotate_turns + 1) % 4
                set_banner(f"rotation: {rotate_turns * 90} deg")
            elif key == "s":
                smoothing_enabled = not smoothing_enabled
                reset_tracking()
                set_banner(f"smoothing: {'ON' if smoothing_enabled else 'OFF'}")
            elif key == "v":
                show_pages = not show_pages
                set_banner(f"page view: {'ON' if show_pages else 'OFF'}")
            elif key == "m":
                mode = MODE_SPLIT if mode == MODE_SINGLE else MODE_SINGLE
                reset_tracking()
                set_banner(f"mode: {mode}")
            elif key == "u":
                removed = session.undo_last(1)
                if removed:
                    set_banner(f"Undid {removed[0].path.name} (total: {len(session.pages)})")
                else:
                    set_banner("Nothing to undo")
            elif key == "p":
                if not session.pages:
                    set_banner("No captured pages to export")
                else:
                    try:
                        pdf_path = session.export_pdf(searchable=searchable_pdf, ocr_lang=ocr_lang)
                        set_banner(f"Saved PDF: {pdf_path.name}")
                    except OCRUnavailableError as exc:
                        set_banner(f"OCR unavailable: {exc}")
            elif key == "o":
                if not session.pages:
                    set_banner("No captured pages to OCR")
                else:
                    try:
                        fmt = ocr_fmt or "md"
                        text_path, _ = session.export_text(fmt=fmt, ocr_lang=ocr_lang)
                        set_banner(f"Saved OCR: {text_path.name}")
                    except OCRUnavailableError as exc:
                        set_banner(f"OCR unavailable: {exc}")
    finally:
        source.release()
        cv2.destroyAllWindows()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Real-time & batch book scanner with page detection, enhancement, PDF, and OCR."
    )
    parser.add_argument(
        "-i", "--input", default=None,
        help="Image file, folder of images, or video file (omit to use webcam)."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--width", type=int, default=1280, help="Webcam width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Webcam height (default: 720).")
    parser.add_argument(
        "--mode", choices=(MODE_SINGLE, MODE_SPLIT), default=MODE_SINGLE,
        help="Single page or split two-page spread (default: single)."
    )
    parser.add_argument(
        "--detector", choices=("docaligner", "classical"), default="docaligner",
        help="Page detection backend (default: docaligner)."
    )
    parser.add_argument(
        "--enhance", choices=ENHANCE_MODES, default=ENHANCE_CLEAN,
        help="Scan enhancement filter (default: clean)."
    )
    parser.add_argument(
        "--rotate", type=int, choices=(0, 90, 180, 270), default=0,
        help="Rotate output pages clockwise in degrees (default: 0)."
    )
    parser.add_argument(
        "--auto-capture", action="store_true",
        help="Automatically capture pages when corners stabilize and wait for page turns."
    )
    parser.add_argument(
        "--stable-frames", type=int, default=12,
        help="Consecutive stable frames required for auto-capture (default: 12)."
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output directory for captured PNGs, PDF, and OCR files."
    )
    parser.add_argument("--pdf", action="store_true", help="Export captured pages to a multi-page PDF.")
    parser.add_argument(
        "--searchable-pdf", action="store_true",
        help="Export captured pages to an OCR searchable multi-page PDF."
    )
    parser.add_argument(
        "--ocr", choices=("md", "txt"), default=None,
        help="Extract text from captured pages to Markdown ('md') or plain text ('txt')."
    )
    parser.add_argument(
        "--lang", default="eng",
        help="Tesseract OCR language code, e.g. 'eng', 'eng+fra' (default: eng)."
    )
    parser.add_argument(
        "--headless", action="store_true",
        help="Run without GUI windows (for batch image/video processing)."
    )
    parser.add_argument(
        "--no-flip", action="store_true",
        help="Disable horizontal mirror flip on webcam feed (useful for overhead cameras)."
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    rotate_turns = args.rotate // 90
    detector = create_detector(args.detector)
    session = ScanSession(output_dir=args.output)

    if args.input is not None:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: input path not found: {input_path}", file=sys.stderr)
            return 1

        image_paths = collect_image_paths(input_path)
        if image_paths:
            process_image_paths(
                image_paths, detector, session, mode=args.mode,
                enhance_mode=args.enhance, rotate_turns=rotate_turns,
            )
            finalize_exports(
                session, export_pdf=args.pdf, searchable_pdf=args.searchable_pdf,
                ocr_fmt=args.ocr, ocr_lang=args.lang,
            )
            return 0

        if input_path.is_dir():
            print(f"Error: no supported image files found in {input_path}", file=sys.stderr)
            return 1

        # Treat any other file as a video source.
        if args.headless:
            process_video_headless(
                input_path, detector, session, mode=args.mode,
                enhance_mode=args.enhance, stable_frames=args.stable_frames,
                rotate_turns=rotate_turns, flip=False,
            )
        else:
            source = cv2.VideoCapture(str(input_path))
            if not source.isOpened():
                print(f"Error: could not open video file: {input_path}", file=sys.stderr)
                return 1
            run_interactive(
                source, detector, session, mode=args.mode,
                enhance_mode=args.enhance, auto_capture=args.auto_capture,
                stable_frames=args.stable_frames, rotate_turns=rotate_turns,
                flip=False, searchable_pdf=args.searchable_pdf,
                ocr_fmt=args.ocr or "md", ocr_lang=args.lang,
            )
        finalize_exports(
            session, export_pdf=args.pdf, searchable_pdf=args.searchable_pdf,
            ocr_fmt=args.ocr, ocr_lang=args.lang,
        )
        return 0

    if args.headless:
        print("Error: --headless requires --input (image, directory, or video).", file=sys.stderr)
        return 1

    source = open_camera(index=args.camera, width=args.width, height=args.height)
    run_interactive(
        source, detector, session, mode=args.mode,
        enhance_mode=args.enhance, auto_capture=args.auto_capture,
        stable_frames=args.stable_frames, rotate_turns=rotate_turns,
        flip=not args.no_flip, searchable_pdf=args.searchable_pdf,
        ocr_fmt=args.ocr or "md", ocr_lang=args.lang,
    )
    finalize_exports(
        session, export_pdf=args.pdf, searchable_pdf=args.searchable_pdf,
        ocr_fmt=args.ocr, ocr_lang=args.lang,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
