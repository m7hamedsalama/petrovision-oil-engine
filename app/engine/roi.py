"""Regions of interest: only watch the floor around equipment, and tag each puddle with its asset."""

from __future__ import annotations

from collections.abc import Sequence

Point = tuple[float, float]


def point_in_polygon(point: Point, polygon: Sequence[Point]) -> bool:
    """Ray casting; points on the border count as inside."""
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if min(y1, y2) <= y <= max(y1, y2) and min(x1, x2) <= x <= max(x1, x2):
            # on a horizontal / vertical edge
            if (x2 - x1) * (y - y1) == (y2 - y1) * (x - x1):
                return True
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


class RoiFilter:
    def __init__(self, rois: Sequence[tuple[str, Sequence[Point]]] = ()):
        self.rois: list[tuple[str, list[Point]]] = [(name, list(poly)) for name, poly in rois]

    @classmethod
    def from_settings(cls, rois) -> RoiFilter:
        return cls([(r.name, r.polygon) for r in rois])

    @property
    def enabled(self) -> bool:
        return bool(self.rois)

    def locate(self, point: Point) -> tuple[bool, str | None]:
        """(keep?, asset_id). With no ROIs every point is kept and has no asset."""
        if not self.rois:
            return True, None
        for name, poly in self.rois:
            if point_in_polygon(point, poly):
                return True, name
        return False, None
