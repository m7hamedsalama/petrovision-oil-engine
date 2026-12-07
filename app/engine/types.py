"""Plain data types shared by the engine, the tracker and the services."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels


@dataclass
class Detection:
    """One instance found by the segmentation model in one frame."""

    cls_name: str                       # "oil_leak", "pipe_leak", "water", ...
    conf: float
    bbox: BBox
    area: float                         # mask area in pixels
    polygon: np.ndarray | None = None  # (N, 2) mask outline in frame pixels
    asset_id: str | None = None      # ROI (equipment) the instance sits in

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def to_dict(self) -> dict:
        return {
            "class_name": self.cls_name,
            "confidence": round(self.conf, 4),
            "bbox": [round(v, 1) for v in self.bbox],
            "area_px": round(self.area, 1),
            "asset_id": self.asset_id,
            "polygon": None if self.polygon is None else [[round(float(x), 1), round(float(y), 1)]
                                                           for x, y in self.polygon],
        }
