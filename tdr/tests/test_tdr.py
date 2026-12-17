"""Import d'un CSV TDR (profondeur, température) dans un .exp existant (plugin tdr),
données synthétiques dans un dossier temporaire.

Les tests peuvent utiliser l'interne de SnooPy pour fabriquer des .exp de test (write_exp…) ;
le plugin lui-même n'importe que snoopy.plugin."""
import gc
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from snoopy.io.exp import format_tstart, load_exp, new_epoch_track, save_exp, write_exp  # noqa: E402
from snoopy.scoring import EpochTrack, State  # noqa: E402
from tdr.importer import DEFAULT_GROUP, plan_tdr, write_tdr  # noqa: E402
from tdr.reader import channel_name, parse_times, read_tdr_csv  # noqa: E402

TZ = timezone(timedelta(hours=1))
T0 = datetime(2019, 12, 11, 11, 0, 0, 0, TZ)          # début de l'enregistrement (heure locale)
STATES = [State(0, "ND", "0", "#808080"), State(1, "WK", "1", "#0000ff")]


def _csv(path, start, n, period_s=1.0, gap_after=None, gap_s=0, header="Date_Time,Temperature,Depth,Depth_Filt",
         fmt="%Y-%m-%d %H:%M:%S", sep=","):
    """CSV comme W12_TD.csv : heure sans fuseau, température, profondeur, profondeur filtrée."""
    lines = [header]
    t = start
    for i in range(n):
        if gap_after is not None and i == gap_after:
            t += timedelta(seconds=gap_s)
        lines.append(sep.join([t.strftime(fmt), f"{10 + i * 0.01:.2f}", f"{-0.3 + i * 0.1:.1f}", f"{i * 0.1:.1f}"]))
        t += timedelta(seconds=period_s)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _exp(tmp_path, dur_s=3600, fs=10, hypno=True):
    """.exp v3, un groupe int16 de dur_s à fs Hz qui commence à T0 ; hypnogramme facultatif."""
    bdir = tmp_path / "data"
    bdir.mkdir()
    p = bdir / "RAT_Ephy_2019-12-11_11-00-00-000.bin"
    np.zeros((dur_s * fs, 2), "<i2").tofile(p)
    exp = str(tmp_path / "rat.exp")
    write_exp(exp, [{"Name": "Ephy", "SamplingRate": fs, "AcquisitionType": "int16", "NbChan": 2,
                     "Files": [{"FileName": os.path.relpath(p, tmp_path), "TStart": format_tstart(T0),
                                "Duration": dur_s * 1000}],
                     "Channels": [{"Name": "EEG", "Unit": "V"}, {"Name": "EMG", "Unit": "V"}]}])
    if hypno:
        rec = load_exp(exp)
        t = new_epoch_track(rec, "Hypnogram", STATES, epoch=5, rate=1)
        t.set_range(0, rec.duration, 1)
        save_exp(rec)
        del rec
        gc.collect()
    return exp


# ---------------------------------------------------------------------------- lecture
def test_channel_names_units():
    assert channel_name("Depth") == ("Depth", "m")
    assert channel_name("Depth_Filt") == ("Depth filtered", "m")
    assert channel_name("Temperature") == ("Temperature", "°C")
    assert channel_name("Temp (degC)") == ("Temperature", "°C")
    assert channel_name("Ext_Temp") == ("External temperature", "°C")
    assert channel_name("Pressure [bar]") == ("Pressure", "bar")
    assert channel_name("Wet_Dry")[0] == "Wet / dry"


def test_parse_times_formats():
    iso = parse_times(["2019-12-11 11:00:20", "2019-12-11T11:00:21.500"])
    assert str(iso[0]) == "2019-12-11T11:00:20.000" and str(iso[1]) == "2019-12-11T11:00:21.500"
    assert str(parse_times(["11/12/2019 11:00:20"])[0]).startswith("2019-12-11")      # JJ/MM/AAAA
    assert str(parse_times(["12/13/2019 11:00:20", "12/13/2019 11:00:21"])[0]).startswith("2019-12-13")  # MM/JJ
    assert str(parse_times(["2019/12/11 11:00:20"])[0]).startswith("2019-12-11")


def test_read_like_example(tmp_path):
    p = _csv(tmp_path / "W12_TD.csv", datetime(2019, 12, 11, 11, 0, 20), 500)
    d = read_tdr_csv(p)
    assert [c.name for c in d.columns] == ["Temperature", "Depth", "Depth filtered"]
    assert [c.unit for c in d.columns] == ["°C", "m", "m"]
    assert d.fs == 1.0 and d.n == 500 and d.runs == [(0, 500)]
    assert d.values.dtype == np.float32
    assert d.values[3, 1] == pytest.approx(0.0, abs=1e-6) and d.values[0, 0] == pytest.approx(10.0)
    assert str(d.times[0]) == "2019-12-11T11:00:20.000"


def test_read_gap_semicolon_decimal_comma_metadata(tmp_path):
    p = tmp_path / "tdr.csv"
    lines = ["Logger;TDR-123", "Serial;42", "", "Date;Time;Pressure (dbar);Temp (°C)"]
    t = datetime(2020, 1, 2, 3, 4, 5)
    for i in range(20):
        if i == 10:
            t += timedelta(seconds=60)
        lines.append(f"{t:%d.%m.%Y};{t:%H:%M:%S.%f}"[:-3] + f";{i},5;{20 - i},25")
        t += timedelta(seconds=0.5)
    p.write_text("\n".join(lines), encoding="utf-8")
    d = read_tdr_csv(str(p))
    assert [c.name for c in d.columns] == ["Pressure", "Temperature"]
    assert [c.unit for c in d.columns] == ["dbar", "°C"]
    assert d.fs == 2.0 and d.runs == [(0, 10), (10, 20)]
    assert d.values[1, 0] == pytest.approx(1.5) and d.values[0, 1] == pytest.approx(20.25)
    assert any("trou" in w for w in d.warnings)


def test_read_missing_values_and_duplicates(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("Date_Time,Depth\n2020-01-01 00:00:00,1\n2020-01-01 00:00:01,\n2020-01-01 00:00:01,7\n"
                 "2020-01-01 00:00:02,3\n2020-01-01 00:00:03,4\n", encoding="utf-8")
    d = read_tdr_csv(str(p))
    assert d.n == 4 and np.isnan(d.values[1, 0]) and d.runs == [(0, 4)]
    assert any("répété" in w for w in d.warnings)


def test_read_rejects_unordered(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("Date_Time,Depth\n2020-01-01 00:00:02,1\n2020-01-01 00:00:01,2\n2020-01-01 00:00:03,2\n",
                 encoding="utf-8")
    with pytest.raises(ValueError, match="croissantes"):
        read_tdr_csv(str(p))


# ---------------------------------------------------------------------------- ajout au .exp
def test_add_to_exp_placed_in_time_and_kept(tmp_path):
    exp = _exp(tmp_path)
    # CSV en heure locale (fuseau de l'enregistrement, donné explicitement), commence 10 min après le début
    p = _csv(tmp_path / "W12_TD.csv", datetime(2019, 12, 11, 11, 10, 0), 1200)
    raw = open(p, "rb").read()
    d = read_tdr_csv(p)
    plan = plan_tdr(exp, d, utc_offset_h=None)
    assert plan.ok, plan.errors
    assert plan.group == DEFAULT_GROUP and len(plan.parts) == 1
    rec, bak, n_h = write_tdr(plan)
    assert os.path.isfile(bak)
    assert open(p, "rb").read() == raw                          # CSV intact
    del rec
    gc.collect()

    rec = load_exp(exp)                                         # réouverture : voies gardées
    g = next(g for g in rec.groups if g.name == DEFAULT_GROUP)
    assert g.dtype == "float32" and g.fs == 1.0
    assert [c.name for c in g.channels] == ["Temperature", "Depth", "Depth filtered"]
    assert [c.unit for c in g.channels] == ["°C", "m", "m"]
    seg = g.segments[0]
    assert seg.start_sample / g.fs == pytest.approx(600.0)     # 11:10 = 600 s après le début
    assert os.path.dirname(seg.path) == os.path.join(str(tmp_path), "Signals")
    assert os.path.basename(seg.path) == "W12_TD_2019-12-11_11-10-00-000.bin"
    depth = g.channels[1]
    vals = np.asarray(g.segments[0].data[:5, 1], float) * depth.scale + depth.offset
    assert np.allclose(vals, [-0.3, -0.2, -0.1, 0.0, 0.1], atol=1e-5)
    # l'enregistrement d'origine est intact et couvert ; durée inchangée (CSV à l'intérieur)
    assert rec.duration == pytest.approx(3600.0)
    assert any(isinstance(t, EpochTrack) for t in rec.tracks)
    # ré-import refusé
    plan2 = plan_tdr(exp, read_tdr_csv(p))
    assert not plan2.ok and any("déjà importé" in e for e in plan2.errors)
    del rec, g, seg
    gc.collect()


def test_utc_offset_and_extension(tmp_path):
    exp = _exp(tmp_path, dur_s=600)
    # heures du CSV en UTC : 10:05 UTC = 11:05 locale ; 30 min -> dépasse la fin (11:10)
    p = _csv(tmp_path / "tdr.csv", datetime(2019, 12, 11, 10, 5, 0), 1800)
    plan = plan_tdr(exp, read_tdr_csv(p))                    # défaut : CSV en UTC
    assert plan.ok, plan.errors
    assert plan.start == datetime(2019, 12, 11, 11, 5, 0, tzinfo=TZ)
    rec, _bak, n_h = write_tdr(plan)
    del rec
    gc.collect()
    rec = load_exp(exp)
    assert rec.duration == pytest.approx(300 + 1800)
    g = rec.groups[-1]
    assert g.segments[0].start_sample == 300
    h = next(t for t in rec.tracks if isinstance(t, EpochTrack))
    assert n_h >= 1 and h.end >= rec.duration - 5                # hypnogramme prolongé (vide)
    assert h.value_at(100) == 1 and h.value_at(1500) == 0
    del rec, g, h
    gc.collect()


def test_crop_gap_and_selection(tmp_path):
    exp = _exp(tmp_path, dur_s=600, hypno=False)
    # commence 5 min avant, trou de 60 s, finit après la fin
    p = _csv(tmp_path / "tdr.csv", datetime(2019, 12, 11, 10, 55, 0), 900, gap_after=500, gap_s=60)
    d = read_tdr_csv(p)
    plan = plan_tdr(exp, d, utc_offset_h=1)
    assert plan.ok and any("avant l'enregistrement" in w for w in plan.warnings)
    plan = plan_tdr(exp, d, 1, crop=True, channels=[(1, "Depth", "m")], group_name="Logger")
    assert plan.ok, plan.errors
    assert len(plan.parts) == 2 and plan.group == "Logger"
    assert plan.start == T0 and plan.end <= T0 + timedelta(seconds=600)
    write_tdr(plan)
    gc.collect()
    rec = load_exp(exp)
    assert rec.duration == pytest.approx(600.0)
    g = rec.groups[-1]
    assert g.name == "Logger" and [c.name for c in g.channels] == ["Depth"] and g.n_chan == 1
    assert len(g.segments) == 2
    assert g.segments[0].start_sample == 0                     # coupé au début de l'enregistrement
    assert g.segments[1].start_sample == 500 - 300 + 60        # après le trou
    v0 = float(g.segments[0].data[0, 0])
    assert v0 == pytest.approx(-0.3 + 300 * 0.1, abs=1e-3)     # 301e ligne du CSV
    del rec, g
    gc.collect()


def test_plan_errors(tmp_path):
    exp = _exp(tmp_path, hypno=False)
    d = read_tdr_csv(_csv(tmp_path / "tdr.csv", datetime(2019, 12, 11, 11, 0, 0), 10))
    assert not plan_tdr(exp, d, group_name="Ephy").ok                       # nom déjà pris
    assert not plan_tdr(exp, d, channels=[]).ok                              # aucune voie
    assert not plan_tdr(exp, d, channels=[(0, "A", ""), (1, "a", "")]).ok    # noms en double
    far = read_tdr_csv(_csv(tmp_path / "far.csv", datetime(2021, 1, 1), 10))
    pl = plan_tdr(exp, far)
    assert pl.ok and any("ne recouvre pas" in w for w in pl.warnings)
    assert not plan_tdr(exp, far, crop=True).ok
