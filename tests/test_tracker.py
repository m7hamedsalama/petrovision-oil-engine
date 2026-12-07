"""Temporal logic: a real leak persists and grows; flicker, water and old stains must not alarm."""

from app.engine.tracker import LEVEL_LEAK, LEVEL_STAIN, LEVEL_SUSPECTED, OilLeakTracker, TrackerConfig
from app.engine.types import Detection

FPS = 5.0


def det(area, conf=0.8, cls="oil_leak", box=(100, 100, 200, 200)):
    return Detection(cls_name=cls, conf=conf, bbox=box, area=area)


def run(tracker, frames, start=0.0):
    events, t = [], start
    for dets in frames:
        events += tracker.update(dets, now=t)
        t += 1.0 / FPS
    return events, t


def test_growing_leak_reaches_level_2():
    tr = OilLeakTracker(TrackerConfig())
    frames = [[det(area=1000 + 20 * i, conf=0.6)] for i in range(100)]  # 20 s, area doubles
    events, _ = run(tr, frames)
    levels = [e["level"] for e in events]
    assert levels == [LEVEL_SUSPECTED, LEVEL_LEAK], levels


def test_flicker_never_alerts():
    tr = OilLeakTracker(TrackerConfig())
    # shadow / reflection: detected in 1 frame out of 3
    frames = [[det(area=1500, conf=0.7)] if i % 3 == 0 else [] for i in range(150)]
    events, _ = run(tr, frames)
    assert events == [], events


def test_stable_low_conf_puddle_stays_suspected():
    tr = OilLeakTracker(TrackerConfig())
    frames = [[det(area=2000, conf=0.55)] for _ in range(100)]
    events, _ = run(tr, frames)
    assert [e["level"] for e in events] == [LEVEL_SUSPECTED]


def test_baseline_stain_ignored_until_it_grows():
    box = (100, 100, 200, 200)
    tr = OilLeakTracker(TrackerConfig(), baseline_boxes=[box])
    frames = [[det(area=2000, box=box)] for _ in range(50)]
    events, t = run(tr, frames)
    assert events == []
    assert list(tr.tracks.values())[0].level == LEVEL_STAIN
    # the old stain starts growing -> new leak
    frames = [[det(area=2000 + 40 * i, box=box)] for i in range(100)]
    events, _ = run(tr, frames, start=t)
    assert LEVEL_LEAK in [e["level"] for e in events]


def test_water_is_ignored():
    tr = OilLeakTracker(TrackerConfig())
    frames = [[det(area=3000, conf=0.9, cls="water")] for _ in range(100)]
    events, _ = run(tr, frames)
    assert events == [] and not tr.tracks



def test_pipe_leak_also_alerts():
    tr = OilLeakTracker(TrackerConfig())
    frames = [[det(area=1000 + 20 * i, conf=0.6, cls="pipe_leak")] for i in range(100)]
    events, _ = run(tr, frames)
    assert [e["level"] for e in events] == [LEVEL_SUSPECTED, LEVEL_LEAK]
    assert events[-1]["class"] == "pipe_leak"
