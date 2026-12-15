"""Live page detection with DocAligner plus corner tracking, with a flattened page view beside the feed.

Keys:  m  toggle single / split mode (split tracks the left and right page separately)
       s  toggle corner smoothing
       v  toggle the flattened page view shown beside the camera feed
       0, q or Esc  quit
"""
import cv2
import numpy

from common import (BLUE, GREEN, draw_quad, open_camera, put_status,
                    read_key, render_pages_panel)
from detection import (FRAME_PAD, MODE_SINGLE, MODE_SPLIT, REGION_OVERLAP_FRACTION,
                       ROUGH_BBOX_REFRESH_INTERVAL, PageDetector, detect_in_region,
                       get_page_regions)
from tracking import CornerTracker, RoughBox

PANEL_WIDTH = 640                 # width of the flattened-page panel beside the camera feed
MAX_WINDOW_WIDTH = 1400           # combined view is scaled down to fit smaller screens


def main():
    detector = PageDetector()
    source = open_camera()

    mode = MODE_SINGLE
    smoothing_enabled = True
    show_pages = True
    trackers = {name: CornerTracker() for name in ("full", "left", "right")}
    rough_box = RoughBox()
    frames_since_refresh = ROUGH_BBOX_REFRESH_INTERVAL

    def reset_tracking():
        nonlocal frames_since_refresh
        for tracker in trackers.values():
            tracker.reset()
            tracker.smoothing_enabled = smoothing_enabled
        rough_box.reset()
        frames_since_refresh = ROUGH_BBOX_REFRESH_INTERVAL

    try:
        while True:
            has_frame, frame = source.read()
            if not has_frame:
                break
            frame = cv2.flip(frame, 1)
            display = frame.copy()

            # One full-frame detection per frame at most. Single mode tracks its result
            # directly; split mode uses it to place the rough box that gets cropped.
            frames_since_refresh += 1
            full_corners = None
            if (mode == MODE_SINGLE or rough_box.box is None
                    or frames_since_refresh >= ROUGH_BBOX_REFRESH_INTERVAL):
                full_corners = detector.detect(frame)
                rough_box.update(full_corners, frame.shape)
                frames_since_refresh = 0

            if mode == MODE_SINGLE:
                page_corners = trackers["full"].update(full_corners)
                draw_quad(display, page_corners, GREEN, mark_corners=True)
                pages = [("page", page_corners)]
            else:
                (left_crop, left_offset), (right_crop, right_offset) = get_page_regions(
                    frame, rough_box.box)
                left_raw = detect_in_region(detector, left_crop, left_offset)
                right_raw = detect_in_region(detector, right_crop, right_offset)
                left_corners = trackers["left"].update(left_raw)
                right_corners = trackers["right"].update(right_raw)
                draw_quad(display, left_corners, GREEN, mark_corners=True)
                draw_quad(display, right_corners, BLUE, mark_corners=True)
                pages = [("left", left_corners), ("right", right_corners)]

            if rough_box.box is not None:
                x_min, y_min, x_max, y_max = rough_box.box
                cv2.rectangle(display, (x_min, y_min), (x_max, y_max), (255, 255, 255), 2)

            put_status(display, [f"mode: {mode} (press m to toggle)",
                                 f"smoothing: {'ON' if smoothing_enabled else 'OFF'} (press s to toggle)",
                                 f"page view: {'ON' if show_pages else 'OFF'} (press v to toggle)"])
            if show_pages:
                # Warp from the clean frame (`display` has overlays drawn on it).
                panel = render_pages_panel(frame, pages, PANEL_WIDTH, display.shape[0])
                display = numpy.hstack([display, panel])
            if display.shape[1] > MAX_WINDOW_WIDTH:
                scale = MAX_WINDOW_WIDTH / display.shape[1]
                display = cv2.resize(display, None, fx=scale, fy=scale,
                                     interpolation=cv2.INTER_AREA)
            cv2.imshow("doc aligner", display)

            key = read_key()
            if key in ("0", "q", "esc"):
                break
            elif key == "s":
                smoothing_enabled = not smoothing_enabled
                reset_tracking()
                print(f"smoothing: {'ON' if smoothing_enabled else 'OFF'}")
            elif key == "v":
                show_pages = not show_pages
                print(f"page view: {'ON' if show_pages else 'OFF'}")
            elif key == "m":
                mode = MODE_SPLIT if mode == MODE_SINGLE else MODE_SINGLE
                reset_tracking()
                print(f"mode: {mode}")
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
