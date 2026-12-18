# book_scanner

Real-time and batch book scanner for a webcam, video file, or image folder. Detects single pages or two-page spreads, smooths corners over time, warps pages flat, cleans up shadows/contrast, captures pages manually or automatically on page turns, and exports PNGs, multi-page PDFs (image or OCR searchable), and Markdown/plain-text OCR.

There are two approaches to the detection step: a **pretrained neural network** ([DocAligner](https://github.com/DocsaidLab/DocAligner), default) and a **classical OpenCV pipeline** (edges and contours).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scanner.py
```

For OCR (`--ocr` / `--searchable-pdf`), install the Tesseract binary on your system:

```bash
# Ubuntu / Debian
sudo apt install tesseract-ocr
# macOS
brew install tesseract
```

`docaligner-docsaid` is only needed for the default DocAligner backend. Classical scripts and `scanner.py --detector classical` run with OpenCV and NumPy.

## Usage (`scanner.py`)

```bash
# Live webcam with auto-capture, clean scan enhancement, and searchable PDF on exit
python scanner.py --auto-capture --enhance clean --searchable-pdf

# Live webcam in split two-page spread mode (overhead camera, no mirror flip)
python scanner.py --mode split --no-flip --pdf --ocr md

# Batch scan a folder of photos into a searchable PDF + Markdown text
python scanner.py --input path/to/photos/ --output scans/my_book --searchable-pdf --ocr md

# Headlessly auto-capture pages from a recorded video
python scanner.py --input recording.mp4 --headless --pdf --ocr txt
```

### CLI flags

| Flag | Default | Description |
| --- | --- | --- |
| `-i, --input` | webcam | Image file, folder of images, or video file |
| `--camera`, `--width`, `--height` | `0`, `1280`, `720` | Webcam index and resolution |
| `--mode` | `single` | `single` page or `split` two-page spread |
| `--detector` | `docaligner` | `docaligner` or `classical` |
| `--enhance` | `clean` | `none`, `clean` (shadow removal + contrast), or `bw` (B&W document) |
| `--rotate` | `0` | Rotate output pages clockwise (`0`, `90`, `180`, `270`) |
| `--auto-capture` | off | Auto-capture once corners stabilize and wait for a page turn |
| `--stable-frames` | `12` | Consecutive stable frames required for auto-capture |
| `-o, --output` | `scans/session_<ts>` | Output directory for PNGs, PDF, and OCR files |
| `--pdf` | off | Export captured pages to a multi-page PDF |
| `--searchable-pdf` | off | Export captured pages to an OCR searchable multi-page PDF |
| `--ocr` | off | Extract text to `md` (Markdown) or `txt` (plain text) |
| `--lang` | `eng` | Tesseract OCR language code (e.g. `eng`, `eng+fra`) |
| `--headless` | off | Run without GUI windows (batch image/video processing) |
| `--no-flip` | off | Disable webcam horizontal mirror flip |

### Interactive controls

`scanner.py`

| Key | Action |
| --- | --- |
| `Space` / `c` | Capture current page(s) |
| `a` | Toggle auto-capture (stability + page-turn detection) |
| `e` | Cycle enhancement: `none` → `clean` → `bw` |
| `r` | Rotate pages 90° clockwise |
| `m` | Toggle `single` / `split` mode |
| `s` | Toggle corner smoothing |
| `v` | Toggle flattened page preview panel |
| `u` | Undo last captured page |
| `p` | Export PDF now |
| `o` | Run OCR on captured pages now |
| `0`, `q`, `Esc` | Quit (runs any requested `--pdf` / `--ocr` exports) |

`page_identification_learning.py` and `input_testing.py`

| Key | Action |
| --- | --- |
| `1`–`5` (`6` in the learning script) | Switch view: raw, grey, blur, Canny, edge memory (page highlight) |
| `w` / `s`, `d` / `a` | Blur kernel height / width |
| `i` / `k`, `j` / `l` | Canny high / low threshold |
| `c` | Cycle input channel: grayscale, HSV saturation, LAB lightness (learning script) |
| `0`, `Esc` | Quit |

## Modules and scripts

| File | What it does |
| --- | --- |
| `scanner.py` | Main CLI and interactive scanner (webcam, video, image/folder input, capture, enhancement, PDF, OCR). |
| `detection.py` | Shared `PageDetector` (DocAligner), `ClassicalPageDetector`, and split-page region helpers. |
| `enhancement.py` | Illumination/shadow removal (`remove_shadows`), `clean` scan filter, `bw` binarization, rotation. |
| `capture.py` | `StabilityMonitor` (corner stability + page-turn deduplication) and `ScanSession` (PNGs, undo, PDF). |
| `ocr.py` | Tesseract text extraction, Markdown/TXT export, and multi-page searchable PDF merging (`pypdf`). |
| `common.py` | Shared helpers: camera setup, key handling, drawing, corner ordering, perspective warping, side panel. |
| `tracking.py` | Corner smoothing (`CornerTracker`) and the rough page box (`RoughBox`) used in split mode. |
| `page_display_working.py` | Minimal live detector + flattened page preview script. |
| `page_identification_working.py` | Minimal live detector script (no preview panel). |
| `page_identification_learning.py` | Classical edge/contour detector with filter views. |
| `input_testing.py` | Interactive explorer for blur, Canny, and edge-memory filters. |

## Tests

The test suite runs headlessly on synthetic images and video (no webcam required):

```bash
PYTHONPATH=. pytest -v
```
