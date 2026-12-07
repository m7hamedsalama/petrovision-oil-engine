"""
Measure model latency on the target device (the number for the report and the presentation).

    python scripts/benchmark.py --weights app/models/weights/oil_leak_seg_v1.engine --images path/to/frames
    python scripts/benchmark.py --images path/to/frames --device cpu
"""

import argparse
import glob
import os
import statistics
import time

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="app/models/weights/oil_leak_seg_v1.pt")
    ap.add_argument("--images", required=True, help="folder with .jpg/.png frames (ideally from the MC200 camera)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.png")))
    if not files:
        raise SystemExit("no images found")
    frames = [cv2.imread(f) for f in files[: min(len(files), 50)]]

    model = YOLO(args.weights, task="segment")
    for f in frames[:10]:  # warm-up
        model.predict(f, imgsz=args.imgsz, device=args.device, verbose=False)

    pre, inf, post, total = [], [], [], []
    for i in range(args.n):
        t0 = time.perf_counter()
        r = model.predict(frames[i % len(frames)], imgsz=args.imgsz, device=args.device, verbose=False)[0]
        total.append((time.perf_counter() - t0) * 1000)
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])

    def p(xs):
        xs = sorted(xs)
        return f"mean {statistics.mean(xs):6.2f} ms | p95 {xs[int(0.95 * (len(xs) - 1))]:6.2f} ms"

    print(f"weights: {args.weights}  imgsz: {args.imgsz}  runs: {args.n}")
    print("preprocess :", p(pre))
    print("inference  :", p(inf))
    print("postprocess:", p(post))
    print("end-to-end :", p(total), f"| ~{1000 / statistics.mean(total):.1f} fps")


if __name__ == "__main__":
    main()
