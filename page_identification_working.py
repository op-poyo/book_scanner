"""Live page detection with DocAligner (a pretrained neural network) plus corner tracking.

Keys:  m  toggle single / split mode (split tracks the left and right page separately)
       s  toggle corner smoothing
       0, q or Esc  quit
"""
import cv2

from common import BLUE, GREEN, draw_quad, open_camera, put_status, read_key
from detection import (FRAME_PAD, MODE_SINGLE, MODE_SPLIT, REGION_OVERLAP_FRACTION,
                       ROUGH_BBOX_REFRESH_INTERVAL, PageDetector, detect_in_region,
                       get_page_regions)
from tracking import CornerTracker, RoughBox


def main():
    detector = PageDetector()
    source = open_camera()

    mode = MODE_SINGLE
    smoothing_enabled = True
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
                draw_quad(display, trackers["full"].update(full_corners), GREEN, mark_corners=True)
            else:
                (left_crop, left_offset), (right_crop, right_offset) = get_page_regions(
                    frame, rough_box.box)
                left_raw = detect_in_region(detector, left_crop, left_offset)
                right_raw = detect_in_region(detector, right_crop, right_offset)
                draw_quad(display, trackers["left"].update(left_raw), GREEN, mark_corners=True)
                draw_quad(display, trackers["right"].update(right_raw), BLUE, mark_corners=True)

            if rough_box.box is not None:
                x_min, y_min, x_max, y_max = rough_box.box
                cv2.rectangle(display, (x_min, y_min), (x_max, y_max), (255, 255, 255), 2)

            put_status(display, [f"mode: {mode} (press m to toggle)",
                                 f"smoothing: {'ON' if smoothing_enabled else 'OFF'} (press s to toggle)"])
            cv2.imshow("doc aligner", display)

            key = read_key()
            if key in ("0", "q", "esc"):
                break
            elif key == "s":
                smoothing_enabled = not smoothing_enabled
                reset_tracking()
                print(f"smoothing: {'ON' if smoothing_enabled else 'OFF'}")
            elif key == "m":
                mode = MODE_SPLIT if mode == MODE_SINGLE else MODE_SINGLE
                reset_tracking()
                print(f"mode: {mode}")
    finally:
        source.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
