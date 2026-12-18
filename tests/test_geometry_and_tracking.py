"""Tests for geometry helpers, corner tracking, and page detectors."""
import cv2
import numpy
import pytest

from common import order_corners, render_pages_panel, warp_page
from detection import (ClassicalPageDetector, PageDetector, create_detector,
                       detect_in_region, get_page_regions)
from tracking import CornerTracker, RoughBox, is_plausible


def make_synthetic_page_frame(width=640, height=480, rect=(140, 80, 500, 420), text="HELLO"):
    frame = numpy.full((height, width, 3), 30, dtype=numpy.uint8)
    x0, y0, x1, y1 = rect
    cv2.rectangle(frame, (x0, y0), (x1, y1), (240, 240, 240), -1)
    cv2.putText(frame, text, (x0 + 30, (y0 + y1) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 20, 20), 3)
    return frame


def test_order_corners_handles_any_permutation():
    expected = numpy.array([[10, 20], [210, 20], [210, 320], [10, 320]], dtype=numpy.float32)
    shuffled = expected[[2, 0, 3, 1]]
    ordered = order_corners(shuffled)
    numpy.testing.assert_allclose(ordered, expected)


def test_warp_page_flip_and_degenerate():
    frame = numpy.zeros((200, 200, 3), dtype=numpy.uint8)
    # Paint a bright marker on the top-left of the quad.
    frame[20:60, 20:60] = (0, 255, 0)
    quad = numpy.array([[20, 20], [180, 20], [180, 180], [20, 180]], dtype=numpy.float32)

    unflipped = warp_page(frame, quad, flip=False)
    flipped = warp_page(frame, quad, flip=True)
    assert unflipped is not None and flipped is not None
    assert unflipped[10, 10, 1] > 200
    assert flipped[10, -10, 1] > 200

    tiny = numpy.array([[0, 0], [3, 0], [3, 3], [0, 3]], dtype=numpy.float32)
    assert warp_page(frame, tiny) is None
    assert warp_page(frame, None) is None


def test_render_pages_panel_dimensions():
    frame = make_synthetic_page_frame()
    quad = numpy.array([[140, 80], [500, 80], [500, 420], [140, 420]], dtype=numpy.float32)
    panel = render_pages_panel(frame, [("left", quad), ("right", None)], 641, 480, flip=False)
    assert panel.shape == (480, 641, 3)


def test_corner_tracker_smoothing_and_dropout():
    tracker = CornerTracker(smoothing=0.5, downweight=0.25, max_missed_frames=2)
    q1 = numpy.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=numpy.float32)
    q2 = q1 + 10.0

    numpy.testing.assert_allclose(tracker.update(q1), q1)
    blended = tracker.update(q2)
    numpy.testing.assert_allclose(blended, 0.5 * q2 + 0.5 * q1)

    # Single-frame dropout keeps last estimate.
    numpy.testing.assert_allclose(tracker.update(None), blended)
    # Exceeding max_missed_frames resets.
    assert tracker.update(None) is not None
    assert tracker.update(None) is None


def test_is_plausible_rejects_huge_jump_and_area_collapse():
    ref = numpy.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=numpy.float32)
    assert is_plausible(ref + 20, ref)
    assert not is_plausible(ref + 1000, ref)
    tiny = numpy.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=numpy.float32)
    assert not is_plausible(tiny, ref)


def test_rough_box_and_page_regions():
    frame = numpy.zeros((480, 640, 3), dtype=numpy.uint8)
    quad = numpy.array([[100, 50], [540, 50], [540, 430], [100, 430]], dtype=numpy.float32)
    rb = RoughBox(padding=0.1, max_misses=2)
    rb.update(quad, frame.shape)
    assert rb.box is not None

    (left_crop, left_off), (right_crop, right_off) = get_page_regions(frame, rb.box)
    assert left_crop.size > 0 and right_crop.size > 0
    assert left_off[0] < right_off[0]

    # Misses clear the box.
    rb.update(None, frame.shape)
    rb.update(None, frame.shape)
    assert rb.box is not None
    rb.update(None, frame.shape)
    assert rb.box is None


def test_classical_detector_finds_synthetic_page():
    frame = make_synthetic_page_frame()
    detector = create_detector("classical")
    assert isinstance(detector, ClassicalPageDetector)
    corners = detector.detect(frame)
    assert corners is not None and corners.shape == (4, 2)
    # Detected corners should be close to (140, 80) -> (500, 420).
    assert abs(corners[0, 0] - 140) < 15
    assert abs(corners[0, 1] - 80) < 15
    assert abs(corners[2, 0] - 500) < 15
    assert abs(corners[2, 1] - 420) < 15


def test_detect_in_region_adds_offset():
    frame = make_synthetic_page_frame()
    detector = ClassicalPageDetector()
    crop = frame[40:460, 100:540]
    corners = detect_in_region(detector, crop, (100, 40))
    assert corners is not None
    assert abs(corners[0, 0] - 140) < 15
    assert abs(corners[0, 1] - 80) < 15


def test_docaligner_detector_finds_synthetic_page():
    rng = numpy.random.default_rng(0)
    frame = rng.integers(30, 65, (600, 800, 3), dtype=numpy.uint8)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)
    pts = numpy.array([[150, 80], [640, 100], [660, 520], [130, 500]], dtype=numpy.int32)
    cv2.fillConvexPoly(frame, pts, (240, 238, 232))
    for i in range(8):
        cv2.putText(frame, f"Line {i + 1}: The quick brown fox jumps over the lazy dog",
                    (185, 140 + i * 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)

    detector = PageDetector()
    corners = detector.detect(frame)
    assert corners is not None and corners.shape == (4, 2)
    assert abs(corners[0, 0] - 150) < 20
    assert abs(corners[2, 0] - 660) < 20


def test_create_detector_rejects_unknown_backend():
    with pytest.raises(ValueError):
        create_detector("unknown")
