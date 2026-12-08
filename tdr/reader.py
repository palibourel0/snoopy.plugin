"""Lecture d'un CSV d'enregistreur TDR (profondeur, température…), sans interface.

Format attendu (ex. W12_TD.csv) : une ligne d'en-tête, puis une ligne par mesure ::

    Date_Time,Temperature,Depth,Depth_Filt
    2019-12-11 11:00:20,10.5,-0.3,0.0

* heure : une colonne (« Date_Time », « Time »…) ou deux (« Date » + « Time ») ; formats
  AAAA-MM-JJ, AAAA/MM/JJ, JJ/MM/AAAA, JJ.MM.AAAA, JJ-MM-AAAA (MM/JJ/AAAA reconnu si le jour
  dépasse 12), heure hh:mm:ss[.fff] ; sans fuseau (le fuseau est choisi à l'import) ;
* séparateur « , », « ; » ou tabulation ; virgule décimale acceptée avec « ; » ou tabulation ;
* lignes de métadonnées avant l'en-tête ignorées ; valeurs vides ou illisibles -> NaN ;
* fréquence = intervalle médian ; un trou (intervalle différent de plus d'une demi-période)
  coupe l'enregistrement en plusieurs morceaux (un .bin chacun à l'import).

Noms des voies : en anglais sans abréviation (« Depth_Filt » -> « Depth filtered ») ; unité
d'après le nom ou l'en-tête (« Depth (m) ») : profondeur m, température °C.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

_DATE_RE = re.compile(r'^\s*"?(\d{1,4})[-/.](\d{1,2})[-/.](\d{1,4})')
_UNIT_RE = re.compile(r"^(.*?)\s*[(\[]\s*([^)\]]*)\s*[)\]]\s*$")

# mots du nom de colonne (minuscules, sans séparateurs) -> nom complet, unité par défaut
KNOWN = {
    "depth": ("Depth", "m"),
    "depthfilt": ("Depth filtered", "m"),
    "depthfiltered": ("Depth filtered", "m"),
    "depthcorrected": ("Depth corrected", "m"),
    "depthcorr": ("Depth corrected", "m"),
    "temperature": ("Temperature", "°C"),
    "temp": ("Temperature", "°C"),
    "externaltemperature": ("External temperature", "°C"),
    "externaltemp": ("External temperature", "°C"),
    "internaltemperature": ("Internal temperature", "°C"),
    "internaltemp": ("Internal temperature", "°C"),
    "watertemperature": ("Water temperature", "°C"),
    "watertemp": ("Water temperature", "°C"),
    "pressure": ("Pressure", "dbar"),
    "light": ("Light", ""),
    "lightlevel": ("Light level", ""),
    "wetdry": ("Wet / dry", ""),
    "conductivity": ("Conductivity", ""),
    "salinity": ("Salinity", ""),
}
# abréviations développées dans les autres noms
WORDS = {"filt": "filtered", "temp": "temperature", "ext": "external", "int": "internal",
         "corr": "corrected", "press": "pressure"}
UNIT_ALIASES = {"degc": "°C", "deg c": "°C", "c": "°C", "°c": "°C", "celsius": "°C", "m": "m",
                "meters": "m", "metres": "m", "meter": "m", "metre": "m"}


@dataclass
class TdrColumn:
    source: str            # nom dans le CSV
    name: str              # nom de la voie (anglais, sans abréviation)
    unit: str


@dataclass
class TdrData:
    path: str
    columns: list = field(default_factory=list)     # [TdrColumn]
    times: np.ndarray = None                        # datetime64[ms], heure du CSV (sans fuseau)
    values: np.ndarray = None                       # (n, voies) float32
    fs: float = 0.0
    runs: list = field(default_factory=list)        # [(i0, i1)] morceaux réguliers (indices de lignes)
    warnings: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return 0 if self.values is None else len(self.values)

    @property
    def period_ms(self) -> float:
        return 1000.0 / self.fs if self.fs else 0.0


def channel_name(source: str) -> tuple[str, str]:
    """Nom de colonne du CSV -> (nom de voie, unité)."""
    s = source.strip().strip('"').strip()
    unit = ""
    m = _UNIT_RE.match(s)
    if m:
        s, unit = m.group(1).strip(), m.group(2).strip()
        unit = UNIT_ALIASES.get(unit.lower(), unit)
    key = re.sub(r"[^a-z0-9]", "", s.lower())
    if key in KNOWN:
        name, u = KNOWN[key]
        return name, unit or u
    words = [w for w in re.split(r"[_\s\-.]+|(?<=[a-z])(?=[A-Z])", s) if w]
    words = [WORDS.get(w.lower(), w.lower()) for w in words]
    name = " ".join(words).capitalize() if words else s
    if not unit:
        if "depth" in name.lower():
            unit = "m"
        elif "temperature" in name.lower():
            unit = "°C"
    return name, unit


def _split(line: str, sep: str) -> list[str]:
    return [c.strip().strip('"').strip() for c in line.split(sep)]


def _sniff(lines: list[str]):
    """(index de l'en-tête ou -1, index de la 1re ligne de données, séparateur)."""
    first = next((i for i, ln in enumerate(lines) if _DATE_RE.match(ln)), None)
    if first is None:
        raise ValueError("aucune ligne datée (AAAA-MM-JJ hh:mm:ss…) dans le début du fichier")
    data = lines[first]
    sep = max((",", ";", "\t"), key=lambda c: data.count(c))
    if data.count(sep) == 0:
        raise ValueError("séparateur de colonnes non reconnu (« , », « ; » ou tabulation)")
    hdr = first - 1
    while hdr >= 0 and not lines[hdr].strip():
        hdr -= 1
    if hdr >= 0 and lines[hdr].count(sep) != data.count(sep):
        hdr = -1
    return hdr, first, sep


def _time_columns(header: list[str], first_row: list[str]) -> list[int]:
    """Colonnes de l'heure : « date » / « time » dans l'en-tête, sinon la 1re (+ la 2e si
    elle ne contient qu'une heure)."""
    named = [i for i, h in enumerate(header) if re.search(r"date|time|heure|timestamp", h, re.I)]
    if named:
        named = named[:2]
        if len(named) == 2 and named[1] != named[0] + 1:
            named = named[:1]
        if len(named) == 2 and not re.fullmatch(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?", first_row[named[1]]):
            named = named[:1]
        return named
    if len(first_row) > 1 and re.fullmatch(r"\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?", first_row[1]):
        return [0, 1]
    return [0]


def parse_times(strings) -> np.ndarray:
    """Chaînes d'heure -> datetime64[ms] (sans fuseau)."""
    strings = [s.strip().strip('"').replace("T", " ") for s in strings]
    if not strings:
        return np.zeros(0, "datetime64[ms]")
    m = _DATE_RE.match(strings[0])
    if m is None:
        raise ValueError(f"heure illisible : « {strings[0]} »")
    a, b, _c = m.groups()
    if len(a) == 4:                                     # AAAA-MM-JJ / AAAA/MM/JJ
        if not re.match(r"^\d{4}-\d{2}-\d{2}", strings[0]):
            strings = [re.sub(r"^(\d{4})[/.](\d{1,2})[/.](\d{1,2})",
                              lambda q: f"{q[1]}-{int(q[2]):02d}-{int(q[3]):02d}", s) for s in strings]
    else:                                               # JJ/MM/AAAA (ou MM/JJ/AAAA si le jour dépasse 12)
        rx = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})")
        heads = [rx.match(s) for s in strings[:: max(1, len(strings) // 2000)]]
        month_first = any(h and int(h[2]) > 12 for h in heads)

        def iso(q):
            d, mo = (q[2], q[1]) if month_first else (q[1], q[2])
            return f"{q[3]}-{int(mo):02d}-{int(d):02d}"
        strings = [rx.sub(iso, s) for s in strings]
    try:
        return np.array(strings, dtype="datetime64[ms]")
    except ValueError as e:
        raise ValueError(f"heure illisible ({e})") from None


def _values(lines, sep, cols, decimal_comma):
    if decimal_comma:
        lines = [ln.replace(",", ".") for ln in lines]
    try:
        return np.loadtxt(lines, delimiter=sep, usecols=cols, dtype=np.float64, ndmin=2,
                          quotechar='"', comments=None)
    except ValueError:                                   # valeurs vides ou illisibles : NaN
        out = np.full((len(lines), len(cols)), np.nan)
        for r, ln in enumerate(lines):
            f = ln.split(sep)
            for j, c in enumerate(cols):
                try:
                    out[r, j] = float(f[c].strip().strip('"'))
                except (ValueError, IndexError):
                    pass
        return out


def read_tdr_csv(path: str, max_rows: int | None = None) -> TdrData:
    """Lit le CSV entier (≈ 2 s pour 2,6 millions de lignes). max_rows : aperçu."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        head = [f.readline() for _ in range(60)]
        rest = f.read()
    lines = [ln.rstrip("\r\n") for ln in head if ln] + rest.splitlines()
    del rest
    hdr_i, first, sep = _sniff(lines[:60])
    first_row = _split(lines[first], sep)
    header = _split(lines[hdr_i], sep) if hdr_i >= 0 else [f"Column {i + 1}" for i in range(len(first_row))]
    data = [ln for ln in lines[first:] if ln.strip()]
    del lines
    if max_rows is not None:
        data = data[:max_rows]
    tcols = _time_columns(header, first_row)
    vcols = [i for i in range(len(header)) if i not in tcols]
    if not vcols:
        raise ValueError("aucune colonne de valeurs à côté de l'heure")
    out = TdrData(os.path.abspath(path))
    for i in vcols:
        name, unit = channel_name(header[i])
        out.columns.append(TdrColumn(header[i], name, unit))

    if len(tcols) == 1 and tcols[0] == 0:
        k = data[0].index(sep)
        fixed = all(len(ln) > k and ln[k] == sep for ln in data[:: max(1, len(data) // 1000)])
        tstr = [ln[:k] for ln in data] if fixed else [ln.split(sep, 1)[0] for ln in data]
    else:
        parts = [ln.split(sep) for ln in data]
        tstr = [" ".join(p[c] for c in tcols) for p in parts]
        del parts
    out.times = parse_times(tstr)
    del tstr
    decimal_comma = sep != "," and "," in "".join(first_row[i] for i in vcols)
    out.values = _values(data, sep, vcols, decimal_comma).astype(np.float32)
    _regularity(out)
    return out


def _regularity(d: TdrData):
    t = d.times.astype(np.int64)
    dup = np.flatnonzero(np.diff(t) == 0) + 1
    if len(dup):                                         # horodatage répété : 1re mesure gardée
        keep = np.ones(len(t), bool)
        keep[dup] = False
        d.times, d.values, t = d.times[keep], d.values[keep], t[keep]
        d.warnings.append(f"{len(dup)} horodatage(s) répété(s) : seule la première mesure est gardée")
    if len(t) < 2:
        raise ValueError("moins de deux mesures : fréquence inconnue")
    dt = np.diff(t)
    if (dt < 0).any():
        i = int(np.flatnonzero(dt < 0)[0])
        raise ValueError(f"heures non croissantes (ligne {i + 2} des données : {d.times[i + 1]})")
    period = float(np.median(dt))
    if len(dup) > len(t):
        raise ValueError("plusieurs mesures par horodatage : fréquence illisible (heure sans fraction de seconde ?)")
    d.fs = 1000.0 / period
    cut = np.flatnonzero(np.abs(dt - period) > period / 2) + 1
    bounds = np.r_[0, cut, len(t)]
    d.runs = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    if len(d.runs) > 1:
        d.warnings.append(f"{len(d.runs) - 1} trou(s) ou saut(s) d'horloge : {len(d.runs)} morceaux")


__all__ = ["KNOWN", "TdrColumn", "TdrData", "channel_name", "parse_times", "read_tdr_csv"]
