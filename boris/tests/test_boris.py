import json
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from boris.project import (TimeMapper, behavior_states, default_ref, import_boris, read_boris,  # noqa: E402
                              split_events)
from snoopy.scoring.tracks import EventTrack, MarkerTrack  # noqa: E402

TZ = timezone(timedelta(hours=1))


def _project(tmp_path, offset=0.0, video="C:/x/seal_cam1.avi"):
    pj = {"project_name": "p", "subjects_conf": {},
          "behaviors_conf": {
              "0": {"type": "State event", "key": "b", "code": "breathing", "description": "nostril\topen\nyes",
                    "color": "red", "category": "c", "modifiers": "", "excluded": ""},
              "1": {"type": "Point event", "key": "m", "code": "movement", "description": "", "color": "",
                    "category": "", "modifiers": "", "excluded": ""}},
          "observations": {"o1": {"type": "MEDIA", "date": "2026-11-09T10:00:00", "time offset": offset,
                                  "file": {"1": [video], "2": []}, "media_info": {"length": {video: 100.0}},
                                  "observation time interval": [0, 0],
                                  "events": [[offset + 2, "", "breathing", "", "", 30],
                                             [offset + 3, "", "movement", "", "hi", 45],
                                             [offset + 5, "", "breathing", "", "", 75],
                                             [offset + 9, "", "breathing", "", "", 135]]}}}
    p = tmp_path / "t.boris"
    p.write_text(json.dumps(pj), encoding="utf-8")
    return read_boris(str(p))


def _rec(tmp_path):
    return SimpleNamespace(start=datetime(2026, 1, 25, 12, 0, tzinfo=TZ), duration=10000.0, videos=[], tracks=[],
                           path=str(tmp_path / "rec.exp"), groups=[])


def test_read_and_pair(tmp_path):
    pj = _project(tmp_path)
    st = behavior_states(pj)
    assert [(s.code, s.label, s.key, s.color) for s in st][:1] == [(1, "breathing", "b", "#ff0000")]
    assert st[0].description == "nostril\topen\nyes"            # description seule (pas de catégorie)
    states, points = split_events(pj, pj.observations[0])
    assert [(i.start, i.stop, i.unpaired) for i in states] == [(2, 5, False), (9, 100, True)]
    assert points == [(3, "", "movement", "", "hi")]


def test_time_references(tmp_path):
    rec = _rec(tmp_path)
    o = _project(tmp_path).observations[0]
    assert default_ref(o) == "rec"
    assert TimeMapper(o, rec, "rec", extra=1.5)(2.0) == 3.5
    t0 = datetime(2026, 1, 25, 12, 10, tzinfo=TZ).timestamp()          # offset absolu (Unix UTC)
    o = _project(tmp_path, offset=t0).observations[0]
    assert default_ref(o) == "epoch"
    assert abs(TimeMapper(o, rec, "epoch")(t0 + 2) - 602.0) < 1e-3
    assert abs(TimeMapper(o, rec, "epoch", extra=-60)(t0 + 2) - 542.0) < 1e-3
    # offset calculé avec l'heure locale UTC+1 prise pour de l'UTC : même horloge, 1 h plus tôt en absolu
    assert abs(TimeMapper(o, rec, "epoch", utc_hours=1)(t0 + 2) - (602.0 - 3600)) < 1e-3
    assert TimeMapper(o, rec, "epoch", utc_hours=1).offset_text().endswith("UTC+1")


def test_import_saves_in_events_and_reloads(tmp_path):
    rec = _rec(tmp_path)
    pj = _project(tmp_path, offset=datetime(2026, 1, 25, 12, 10, tzinfo=TZ).timestamp())
    o = pj.observations[0]
    tracks, stats = import_boris(rec, pj, [(o, TimeMapper(o, rec, "epoch"))], name="B")
    assert stats["states"] == 2 and stats["points"] == 1
    ev, mk = tracks
    for t in tracks:
        assert os.path.dirname(t.path) == str(tmp_path / "Events") and os.path.isfile(t.path)
    # relecture sans états connus : tout vient de l'en-tête du fichier
    ev2 = EventTrack("x").load_file(ev.path, 0.0, rec.start)
    assert [(s.code, s.label, s.key, s.color) for s in ev2.states] == [(s.code, s.label, s.key, s.color) for s in ev.states]
    assert ev2.states[0].description == "nostril open\nyes"     # tabulation -> espace, retour ligne conservé
    assert [(round(e.start, 3), round(e.end, 3), e.code) for e in ev2.events] == [(602, 605, 1), (609, 700, 1)]
    assert ev2.source.endswith("t.boris")
    assert ev2.states[0].category == "c"                         # Category de l'éthogramme
    assert ev2.meta["boris_time_offset_o1"].startswith("2026-01-25 11:10:00.000 UTC+0")   # offset importé
    assert [s.label for s in mk.states] == ["movement"]           # Point event -> liste de marqueurs
    mk2 = MarkerTrack("y").load_file(mk.path, 0.0, rec.start)
    assert [(round(m.time, 3), m.code, m.comment) for m in mk2.markers] == [(603, 2, "hi")]
    # décalage après import
    ev2.shift(-2.5)
    assert round(ev2.events[0].start, 3) == 599.5 and ev2.dirty
    # nouvel import du même nom : pas d'écrasement
    t2, _ = import_boris(rec, pj, [(o, TimeMapper(o, rec, "epoch"))], name="B")
    assert t2[0].path != ev.path and os.path.isfile(ev.path)
