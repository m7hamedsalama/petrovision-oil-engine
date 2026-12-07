"""
Explain what the engine sees on one image: every leak-model instance, the person boxes,
and whether the person filter keeps or drops each instance (and why).

    python scripts/diagnose_frame.py outputs/captures/cam-01_1796327785139.jpg
    python scripts/diagnose_frame.py frame.jpg --save outputs/captures/diagnosis.jpg

Press s in scripts/run_live.py to save a frame first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from app.core.config import load_settings  # noqa: E402
from app.engine.oil_engine import OilLeakEngine  # noqa: E402
from app.engine.person_filter import PersonFilter, inside_fraction  # noqa: E402
from app.engine.rendering import draw_detections, draw_persons  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--save", default=None, help="write an annotated copy here")
    args = ap.parse_args()

    s = load_settings()
    pf_cfg = s.person_filter
    print(f"profile={s.profile} | weights={s.model.weights} | person_filter.enabled={pf_cfg.enabled}")

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"Cannot read {args.image}")
    h, w = frame.shape[:2]

    # 1) leak model alone (no person filter)
    engine = OilLeakEngine(s.weights_path, s.model.classes, imgsz=s.model.imgsz, conf=s.model.candidate_conf,
                           device=s.model.device, half=s.model.half, min_area_px=s.runtime.min_area_px).load()
    raw = engine.predict(frame)

    # 2) person detector
    pf = PersonFilter(weights=pf_cfg.weights, conf=pf_cfg.conf, max_inside=pf_cfg.max_inside, pad=pf_cfg.pad,
                      imgsz=s.model.imgsz, device=engine.device, half=engine.half).load()
    persons = pf.detect(frame)

    print(f"\nimage {w}x{h} | leak-model instances: {len(raw)} | persons: {len(persons)}")
    for i, p in enumerate(persons):
        print(f"  person {i}: box {[round(v) for v in p]}")
    print()
    for i, d in enumerate(raw):
        share = max((inside_fraction(d.bbox, p) for p in persons), default=0.0)
        box_area = (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) / (w * h)
        verdict = "DROPPED (on a person)" if share >= pf_cfg.max_inside else "KEPT"
        print(f"  #{i} {d.cls_name:9s} conf {d.conf:.2f} | box {[round(v) for v in d.bbox]} "
              f"| box = {box_area:.0%} of frame | mask {d.area / (w * h):.0%} of frame "
              f"| inside person {share:.0%} -> {verdict}")

    if args.save:
        vis = draw_detections(frame.copy(), raw)
        draw_persons(vis, persons)
        cv2.imwrite(args.save, vis)
        print(f"\nsaved {args.save}")


if __name__ == "__main__":
    main()
