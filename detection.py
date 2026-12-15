"""Shared page detectors and split-page region helpers."""
import cv2
import numpy

from common import order_corners

MODE_SINGLE = "single"
MODE_SPLIT = "split"

FRAME_PAD = 50                    # black border added so corners on the frame edge can be found
REGION_OVERLAP_FRACTION = 0.05    # left/right crops overlap by this fraction of the page width
ROUGH_BBOX_REFRESH_INTERVAL = 1   # split mode: full-frame detection every N frames (1 = every frame)

CLASSICAL_MIN_AREA_FRACTION = 0.05
CLASSICAL_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


class PageDetector:
    """DocAligner wrapped with the preprocessing that makes it more reliable."""

    def __init__(self, frame_pad=FRAME_PAD):
        from docaligner import DocAligner

        self.frame_pad = frame_pad
        print("Loading DocAligner model...")
        self.model = DocAligner()
        print("Model loaded.")
        # CLAHE contrast enhancement helps detection when the page first appears.
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _enhance(self, image):
        lightness, a, b = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
        merged = cv2.merge((self.clahe.apply(lightness), a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def detect(self, image):
        """Return the page's four corners in `image` coordinates, or None."""
        if image is None or image.size == 0:
            return None
        pad = self.frame_pad
        padded = cv2.copyMakeBorder(self._enhance(image), pad, pad, pad,
                                    pad, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        corners = self.model(padded)
        if corners is None or len(corners) != 4:
            return None
        return order_corners(numpy.asarray(corners, dtype=numpy.float32) - pad)


class ClassicalPageDetector:
    """Edge-and-contour page detector with the same `.detect(image)` interface as PageDetector."""

    def __init__(self, canny_low=80, canny_high=150, min_area_fraction=CLASSICAL_MIN_AREA_FRACTION):
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.min_area_fraction = min_area_fraction

    def detect(self, image):
        """Return the largest convex four-sided contour in `image`, or None."""
        if image is None or image.size == 0:
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        smoothed = cv2.bilateralFilter(gray, 9, 75, 75)
        edges = cv2.Canny(smoothed, self.canny_low, self.canny_high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, CLASSICAL_CLOSE_KERNEL)

        min_area = self.min_area_fraction * image.shape[0] * image.shape[1]
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                return order_corners(approx.reshape(4, 2))
        return None


def create_detector(backend="docaligner"):
    """Instantiate a detector by backend name ('docaligner' or 'classical')."""
    if backend == "docaligner":
        return PageDetector()
    if backend == "classical":
        return ClassicalPageDetector()
    raise ValueError(f"Unknown detector backend: {backend!r} (expected 'docaligner' or 'classical')")


def get_page_regions(frame, box, overlap_fraction=REGION_OVERLAP_FRACTION):
    """Left and right crops as (crop, (x_offset, y_offset)).

    Uses the rough box around the page, or the whole frame if there is none yet.
    """
    if box is None:
        mid = frame.shape[1] // 2
        return [(frame[:, :mid], (0, 0)), (frame[:, mid:], (mid, 0))]

    x_min, y_min, x_max, y_max = box
    width = x_max - x_min
    mid_x = x_min + width // 2
    overlap = int(width * overlap_fraction)
    left_x0, left_x1 = x_min, min(x_max, mid_x + overlap)
    right_x0, right_x1 = max(x_min, mid_x - overlap), x_max
    return [(frame[y_min:y_max, left_x0:left_x1], (left_x0, y_min)),
            (frame[y_min:y_max, right_x0:right_x1], (right_x0, y_min))]


def detect_in_region(detector, crop, offset):
    """Detect within a crop and convert the corners back to full-frame coordinates."""
    corners = detector.detect(crop)
    if corners is None:
        return None
    return corners + numpy.asarray(offset, dtype=numpy.float32)
