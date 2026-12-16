"""Le CSV exporté par SnooPy (Scorage ▸ Exporter, format BORIS) se relit par « Événements BORIS (.csv) »."""
from datetime import datetime, timedelta, timezone

import numpy as np

from boris.csvrows import behaviors, import_rows, read_boris_csv
from snoopy.io.csvexport import write_events_csv
from snoopy.scoring.tracks import EpochTrack, EventTrack, Marker, MarkerTrack, State

TZ = timezone(timedelta(hours=1))


class _Rec:
    start = datetime(2026, 1, 30, 8, 0, 0, tzinfo=TZ)
    duration = 3600.0
    path = "C:/x/rec26.exp"


def _tracks():
    h = EpochTrack("Hypno", [State(0, "ND"), State(1, "AW", "1", "#0000ff", "awake", "Wake"),
                             State(3, "SWS", "3", "#ff0000")], epoch=30.0, rate=1 / 30)
    h.values = np.array([0, 1, 1, 1, 3, 3, 0, 0, 3, 1], dtype="int16")     # 10 époques de 30 s
    ev = EventTrack("Breathing", [State(1, "breath", "b", "#00ff00")])
    ev.add(100.0, 104.5, 1, "deep")
    mk = MarkerTrack("Mvt", [State(1, "move", "m")])
    mk.markers = [Marker(50.0, 1, "")]
    return h, ev, mk


def test_export_and_reimport(tmp_path):
    p = str(tmp_path / "out.csv")
    write_events_csv(p, _Rec(), list(_tracks()))
    d = read_boris_csv(p)                                 # relu par l'import BORIS (.csv)
    assert {(b[0], b[1]) for b in behaviors(d)} == {("AW", "STATE"), ("SWS", "STATE"), ("breath", "STATE"),
                                                    ("move", "POINT")}
    evt, mkt = EventTrack("E"), MarkerTrack("M")
    s = import_rows(_Rec(), d, evt, mkt)
    assert s["states"] == 5 and s["points"] == 1 and s["outside"] == 0
    aw = next(x for x in evt.events if evt.label(x.code) == "AW")
    assert abs(aw.start - 30.0) < 1e-6 and abs(aw.end - 120.0) < 1e-6
