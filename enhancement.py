"""Scan enhancement filters: shadow removal, clean document mode, and B&W binarization."""
import cv2
import numpy

ENHANCE_NONE = "none"
ENHANCE_CLEAN = "clean"
ENHANCE_BW = "bw"
ENHANCE_MODES = (ENHANCE_NONE, ENHANCE_CLEAN, ENHANCE_BW)


def next_enhance_mode(current):
    """Return the next enhancement mode in ENHANCE_MODES."""
    if current not in ENHANCE_MODES:
        return ENHANCE_CLEAN
    return ENHANCE_MODES[(ENHANCE_MODES.index(current) + 1) % len(ENHANCE_MODES)]


def _estimate_background(channel):
    """Estimate smooth local illumination on a single uint8 channel.

    Works at 1/4 scale so large shadows are estimated smoothly and fast enough
    for real-time webcam display.
    """
    h, w = channel.shape[:2]
    scale = 0.25 if min(h, w) >= 64 else 1.0
    if scale < 1.0:
        small = cv2.resize(channel, (max(8, int(w * scale)), max(8, int(h * scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = channel

    # Dilate removes dark ink strokes so only the paper illumination remains.
    dilate_size = max(5, (min(small.shape[:2]) // 20) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    dilated = cv2.dilate(small, kernel)

    blur_size = max(11, (min(small.shape[:2]) // 6) | 1)
    bg_small = cv2.GaussianBlur(dilated, (blur_size, blur_size), 0)

    if scale < 1.0:
        bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        bg = bg_small
    return numpy.maximum(bg.astype(numpy.float32), 1.0)


def remove_shadows(image):
    """Normalize uneven lighting and shadows on a page image.

    For BGR images, normalizes the LAB lightness channel so color ink and
    illustrations keep their natural hue.
    """
    if image is None or image.size == 0:
        return image

    if image.ndim == 2:
        bg = _estimate_background(image)
        normalized = numpy.clip((image.astype(numpy.float32) / bg) * 255.0, 0, 255)
        return normalized.astype(numpy.uint8)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    bg = _estimate_background(lightness)
    norm_l = numpy.clip((lightness.astype(numpy.float32) / bg) * 255.0, 0, 255).astype(numpy.uint8)
    return cv2.cvtColor(cv2.merge((norm_l, a, b)), cv2.COLOR_LAB2BGR)


def _unsharp_mask(image, amount=0.35, sigma=1.0):
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def enhance_clean(image):
    """Shadow removal, gentle contrast stretch, and light sharpening (preserves color)."""
    no_shadow = remove_shadows(image)
    if no_shadow.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        boosted = clahe.apply(no_shadow)
        return _unsharp_mask(boosted)

    lab = cv2.cvtColor(no_shadow, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    # Stretch the paper background gently toward white while keeping ink dark.
    lo, hi = numpy.percentile(lightness, (1, 98))
    if hi - lo > 10:
        stretched = numpy.clip((lightness.astype(numpy.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
        lightness = stretched.astype(numpy.uint8)
    merged = cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)
    return _unsharp_mask(merged)


def enhance_bw(image):
    """Crisp black-on-white document scan using shadow removal + adaptive thresholding."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    no_shadow = remove_shadows(gray)
    denoised = cv2.GaussianBlur(no_shadow, (3, 3), 0)

    block_size = max(15, (min(denoised.shape[:2]) // 20) | 1)
    block_size = min(block_size, 51)
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, 12
    )
    if image.ndim == 3:
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    return binary


def enhance_page(image, mode=ENHANCE_CLEAN):
    """Apply the requested scan enhancement mode ('none', 'clean', or 'bw')."""
    if image is None or image.size == 0:
        return image
    if mode == ENHANCE_NONE:
        return image.copy()
    if mode == ENHANCE_CLEAN:
        return enhance_clean(image)
    if mode == ENHANCE_BW:
        return enhance_bw(image)
    raise ValueError(f"Unknown enhance mode: {mode!r} (expected one of {ENHANCE_MODES})")


def rotate_page(image, quarter_turns=0):
    """Rotate `image` clockwise by `quarter_turns` * 90 degrees."""
    if image is None:
        return None
    turns = quarter_turns % 4
    if turns == 0:
        return image
    if turns == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if turns == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
