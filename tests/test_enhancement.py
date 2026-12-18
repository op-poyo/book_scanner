"""Tests for scan enhancement (shadow removal, clean mode, B&W mode, rotation)."""
import cv2
import numpy
import pytest

from enhancement import (ENHANCE_BW, ENHANCE_CLEAN, ENHANCE_NONE, enhance_page,
                         next_enhance_mode, remove_shadows, rotate_page)


def make_shadowed_page(width=400, height=300):
    """Create a synthetic white page with a heavy left-to-right shadow and dark text."""
    gradient = numpy.linspace(90, 235, width, dtype=numpy.float32)
    page = numpy.tile(gradient, (height, 1)).astype(numpy.uint8)
    bgr = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    cv2.putText(bgr, "SCANNER", (60, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (15, 15, 15), 4)
    return bgr


def test_remove_shadows_evens_out_illumination():
    shadowed = make_shadowed_page()
    fixed = remove_shadows(shadowed)
    assert fixed.shape == shadowed.shape

    # Compare top paper margin (free of text) on left vs right before and after.
    before_diff = abs(float(shadowed[:40, 20:80].mean()) - float(shadowed[:40, 320:380].mean()))
    after_diff = abs(float(fixed[:40, 20:80].mean()) - float(fixed[:40, 320:380].mean()))
    assert before_diff > 100
    assert after_diff < 25


def test_enhance_modes():
    shadowed = make_shadowed_page()

    raw = enhance_page(shadowed, ENHANCE_NONE)
    numpy.testing.assert_array_equal(raw, shadowed)
    assert raw is not shadowed  # returns a copy

    clean = enhance_page(shadowed, ENHANCE_CLEAN)
    assert clean.shape == shadowed.shape
    assert clean.dtype == numpy.uint8

    bw = enhance_page(shadowed, ENHANCE_BW)
    assert bw.shape == shadowed.shape
    unique_vals = set(numpy.unique(bw).tolist())
    assert unique_vals.issubset({0, 255})
    assert 0 in unique_vals and 255 in unique_vals


def test_enhance_unknown_mode_raises():
    img = make_shadowed_page()
    with pytest.raises(ValueError):
        enhance_page(img, "sepia")


def test_next_enhance_mode_cycles():
    assert next_enhance_mode(ENHANCE_NONE) == ENHANCE_CLEAN
    assert next_enhance_mode(ENHANCE_CLEAN) == ENHANCE_BW
    assert next_enhance_mode(ENHANCE_BW) == ENHANCE_NONE


def test_rotate_page_dimensions():
    img = numpy.zeros((100, 200, 3), dtype=numpy.uint8)
    assert rotate_page(img, 0).shape == (100, 200, 3)
    assert rotate_page(img, 1).shape == (200, 100, 3)
    assert rotate_page(img, 2).shape == (100, 200, 3)
    assert rotate_page(img, 3).shape == (200, 100, 3)
    assert rotate_page(None, 1) is None
