import numpy as np

from app.engine.oil_engine import polygon_area
from app.engine.roi import RoiFilter, point_in_polygon

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]


def test_point_in_polygon():
    assert point_in_polygon((5, 5), SQUARE)
    assert point_in_polygon((0, 5), SQUARE)          # on the border
    assert not point_in_polygon((15, 5), SQUARE)


def test_roi_filter_tags_assets():
    f = RoiFilter([("pump-P101", SQUARE), ("valve-V12", [(20, 0), (30, 0), (30, 10), (20, 10)])])
    assert f.locate((5, 5)) == (True, "pump-P101")
    assert f.locate((25, 5)) == (True, "valve-V12")
    assert f.locate((50, 50)) == (False, None)


def test_no_roi_keeps_everything():
    assert RoiFilter().locate((1e6, 1e6)) == (True, None)


def test_polygon_area():
    assert polygon_area(np.array(SQUARE, dtype=np.float32)) == 100.0
    assert polygon_area(None) == 0.0
