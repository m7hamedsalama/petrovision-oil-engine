"""
Export the trained weights for faster inference on the target device.

    python scripts/export_model.py --format engine            # TensorRT FP16 (run ON the Jetson)
    python scripts/export_model.py --format engine --int8 --data path/to/data.yaml
    python scripts/export_model.py --format onnx              # portable / CPU fallback
    python scripts/export_model.py --format openvino          # Intel CPU / iGPU

A TensorRT engine only works on the GPU + TensorRT version it was built with.
After INT8, re-validate with --validate: if mask mAP50 drops by more than 1-2 points, stay on FP16.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import load_settings  # noqa: E402


def main() -> None:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(settings.weights_path))
    ap.add_argument("--format", default="engine", choices=["engine", "onnx", "openvino", "tflite"])
    ap.add_argument("--imgsz", type=int, default=settings.model.imgsz)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--data", default=None, help="data.yaml with calibration / validation images")
    ap.add_argument("--validate", action="store_true", help="measure mask mAP of the exported model")
    args = ap.parse_args()

    from ultralytics import YOLO

    kwargs = dict(format=args.format, imgsz=args.imgsz)
    if args.format == "engine":
        kwargs.update(half=not args.int8, int8=args.int8, workspace=4)
        if args.int8:
            if not args.data:
                raise SystemExit("--int8 needs --data for calibration images")
            kwargs["data"] = args.data
    elif args.format == "onnx":
        kwargs.update(simplify=True)
    elif args.format == "openvino":
        kwargs.update(half=True)

    path = YOLO(args.weights).export(**kwargs)
    print("exported:", path)

    if args.validate:
        if not args.data:
            raise SystemExit("--validate needs --data")
        m = YOLO(path, task="segment").val(data=args.data, imgsz=args.imgsz, split="test")
        print(f"mask mAP50 = {m.seg.map50:.4f} | mask mAP50-95 = {m.seg.map:.4f}")


if __name__ == "__main__":
    main()
