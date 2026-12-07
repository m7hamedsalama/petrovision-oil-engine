"""
Collect images from a camera (to test the model on your own scenes, or to label later).

    python scripts/capture_frames.py --source "rtsp://USER:PASS@IP:554/stream1" --out outputs/captures/scene01 --every 2
    python scripts/capture_frames.py --source 0 --out outputs/captures/test --show      # s = save, q = quit

Tips: record every scenario (oil, water, shadows, clean floor, night) from the
exact camera position you will use in the demo. Name each folder by scene so you
can split train/val/test by scene later, not by random image.
"""

import argparse
import os
import time

import cv2


def open_source(src: str):
    return cv2.VideoCapture(int(src) if src.isdigit() else src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="RTSP URL, USB index or video file")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between auto saves (0 = manual only)")
    ap.add_argument("--max", type=int, default=2000, help="stop after this many images")
    ap.add_argument("--show", action="store_true", help="show the stream (s = save, q = quit)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cap = open_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.source}. Check the RTSP URL / user / password.")

    saved, last = 0, 0.0
    prefix = os.path.basename(os.path.normpath(args.out))
    while saved < args.max:
        ok, frame = cap.read()
        if not ok:
            print("stream lost, reconnecting...")
            time.sleep(2)
            cap.release()
            cap = open_source(args.source)
            continue

        now = time.time()
        save = args.every > 0 and now - last >= args.every
        if args.show:
            cv2.imshow("capture (s = save, q = quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                save = True
        if save:
            path = os.path.join(args.out, f"{prefix}_{int(now * 1000)}.jpg")
            cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved, last = saved + 1, now
            print(f"[{saved}] {path}  {frame.shape[1]}x{frame.shape[0]}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
