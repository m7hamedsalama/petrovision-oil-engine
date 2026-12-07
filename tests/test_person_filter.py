"""Person filter: leak masks on people are dropped, puddles on the floor are kept."""

import numpy as np

from app.engine.oil_engine import OilLeakEngine
from app.engine.person_filter import PersonFilter, inside_fraction, pad_box, suppress_on_persons
from app.engine.types import Detection

PERSON = (100.0, 50.0, 300.0, 450.0)          # standing worker


def det(box, cls="oil_leak"):
    return Detection(cls_name=cls, conf=0.8, bbox=box, area=1000.0)


def test_inside_fraction():
    assert inside_fraction((150, 100, 250, 200), PERSON) == 1.0
    assert inside_fraction((400, 400, 500, 500), PERSON) == 0.0
    assert abs(inside_fraction((250, 100, 350, 200), PERSON) - 0.5) < 1e-9


def test_hair_dropped_floor_puddle_kept():
    hair = det((150, 60, 250, 140))           # fully on the person
    floor = det((320, 400, 600, 470))         # next to the feet
    feet = det((200, 420, 450, 480))          # puddle partly under the shoes (< 50 % inside)
    kept, dropped = suppress_on_persons([hair, floor, feet], [PERSON], max_inside=0.5)
    assert dropped == [hair]
    assert kept == [floor, feet]


def test_pad_box_stays_in_frame():
    assert pad_box((0, 0, 100, 100), 0.1, 640, 480) == (0.0, 0.0, 110.0, 110.0)


class StubPersonFilter(PersonFilter):
    def __init__(self, boxes):
        super().__init__(max_inside=0.5)
        self.boxes = boxes

    def load(self):
        return self

    def detect(self, frame):
        return list(self.boxes)


def test_engine_applies_the_filter_and_exposes_boxes():
    engine = OilLeakEngine(weights="none.pt", classes=["oil_leak", "pipe_leak", "water"], device="cpu",
                           person_filter=StubPersonFilter([PERSON]))
    hair, floor = det((150, 60, 250, 140)), det((320, 400, 600, 470))
    engine._to_detections = lambda result, roi: [hair, floor]    # bypass the real model
    engine._model = type("M", (), {"predict": lambda self, *a, **k: [None]})()
    out = engine.predict(np.zeros((480, 640, 3), dtype=np.uint8))
    assert out == [floor]
    assert engine.last_person_boxes == [PERSON]


def test_no_person_model_call_when_nothing_detected():
    calls = []

    class Counting(StubPersonFilter):
        def detect(self, frame):
            calls.append(1)
            return []

    kept, persons = Counting([]).filter(np.zeros((10, 10, 3), dtype=np.uint8), [])
    assert kept == [] and persons == [] and calls == []


def test_person_memory_covers_a_missed_frame():
    pf = PersonFilter(hold_seconds=1.0)
    assert pf._with_memory([PERSON], now=10.0) == [PERSON]
    assert pf._with_memory([], now=10.5) == [PERSON]        # detector missed this frame
    assert pf._with_memory([], now=11.6) == []              # person really left
