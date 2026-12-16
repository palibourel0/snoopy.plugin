"""Scorage > Importer > BORIS (.boris).

1. Éthogramme (Key, Code, Type, Description, Color, Category) -> liste d'états des
   pistes (et préréglages d'états réutilisables) : les comportements « State »
   vont dans la piste d'événements, les « Point » dans la piste de marqueurs.
2. « time offset » absolu de chaque observation, lu comme une date dans le fuseau
   UTC+x choisi (0 = vrai horodatage Unix UTC) ; conservé dans l'en-tête des fichiers.
3. Temps de chaque observation : état BORIS (START/STOP) -> événement (début, fin) ;
   événement ponctuel -> marqueur.
Les pistes sont enregistrées en TSV SnooPy dans Events/. Un offset faux se corrige
ici (Décalage) ou après import (Scorage > Décaler les temps de la piste active…)."""
from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHeaderView, QLabel, QLineEdit, QMessageBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from .project import POINT, STATE, TIME_REFS, TimeMapper, behavior_states, default_ref, read_boris, split_events
from snoopy.plugin import tr
from snoopy.plugin import css


def _dt(rec, r):
    if r is None or rec.start is None:
        return "—"
    from datetime import timedelta
    return (rec.start + timedelta(seconds=r)).strftime("%d/%m/%Y %H:%M:%S.%f")[:-3]


def _ro(text, tip=None):
    it = QTableWidgetItem(text)
    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    if tip:
        it.setToolTip(tip)
    return it


class ImportBorisDialog(QDialog):
    ETHO = ("Key", "Code", "Type", "Description", "Color", "Category")
    COLS = ("", "Observation", "États / points", "Time offset (absolu)", "Temps BORIS", "Décalage (s)",
            "Début dans l’enregistrement", "Statut")

    def __init__(self, project, rec, parent=None):
        super().__init__(parent)
        self.pj, self.rec = project, rec
        self.setWindowTitle(f"{tr('Importer un projet BORIS')} — {os.path.basename(project.path)}")
        self.resize(1150, 640)
        lay = QVBoxLayout(self)

        # --- 1. éthogramme
        g1 = QGroupBox(f"1. {tr('Éthogramme')} — {project.name}")
        l1 = QVBoxLayout(g1)
        et = QTableWidget(len(project.behaviors), len(self.ETHO))
        et.setHorizontalHeaderLabels(list(self.ETHO))
        et.verticalHeader().hide()
        colors = {s.label: s.color for s in behavior_states(project)}
        for r, b in enumerate(project.behaviors):
            kind = "State event" if b.kind == STATE else "Point event"
            dest = tr("piste d’événements") if b.kind == STATE else tr("liste de marqueurs")
            et.setItem(r, 0, _ro(b.key))
            et.setItem(r, 1, _ro(b.code))
            et.setItem(r, 2, _ro(kind, f"{kind} → {dest}"))
            et.setItem(r, 3, _ro(b.description, b.description))
            c = _ro(b.color or tr("(auto)"))
            c.setBackground(QColor(colors.get(b.code, "#808080")))
            c.setForeground(QColor("#1a1b26"))
            et.setItem(r, 4, c)
            et.setItem(r, 5, _ro(b.category))
        eh = et.horizontalHeader()
        eh.setSectionResizeMode(QHeaderView.ResizeToContents)
        eh.setSectionResizeMode(3, QHeaderView.Stretch)
        et.setMaximumHeight(min(220, 34 + 26 * max(1, len(project.behaviors))))
        l1.addWidget(et)
        self.save_presets = QCheckBox(tr("Enregistrer aussi l’éthogramme comme préréglage d’états "
                                         "(réutilisable pour de nouvelles pistes)"))
        self.save_presets.setChecked(False)          # l'éthogramme reste dans les pistes importées
        l1.addWidget(self.save_presets)
        lay.addWidget(g1)

        # --- 2 + 3. observations : offset absolu, temps
        g2 = QGroupBox(f"2–3. {tr('Observations : time offset et temps des événements')}")
        l2 = QVBoxLayout(g2)
        tz_form = QFormLayout()
        self.utc = QDoubleSpinBox(minimum=-12, maximum=14, decimals=2, singleStep=0.5, value=0.0)
        self.utc.setPrefix("UTC ")
        self.utc.setSuffix(" h")
        self.utc.setToolTip(tr("Fuseau dans lequel lire le « time offset » absolu : 0 = vrai horodatage Unix UTC ; "
                               "+1 si l’offset a été calculé avec l’heure locale UTC+1 prise pour de l’UTC"))
        self.utc.valueChanged.connect(self._update_all)
        tz_form.addRow(tr("Fuseau du time offset"), self.utc)
        l2.addLayout(tz_form)
        n = len(project.observations)
        self.table = QTableWidget(n, len(self.COLS))
        self.table.setHorizontalHeaderLabels([tr(c) for c in self.COLS])
        self.table.verticalHeader().hide()
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(7, QHeaderView.Stretch)
        self.checks, self.refs, self.shifts = [], [], []
        for r, o in enumerate(project.observations):
            cb = QCheckBox()
            self.table.setCellWidget(r, 0, cb)
            self.checks.append(cb)
            self.table.setItem(r, 1, _ro(o.id, o.id))
            st, pt = split_events(project, o)
            self.table.setItem(r, 2, _ro(f"{len(st)} / {len(pt)}"))
            combo = QComboBox()
            for k, lab in TIME_REFS:
                combo.addItem(tr(lab), k)
            combo.setCurrentIndex(max(0, combo.findData(default_ref(o))))
            combo.currentIndexChanged.connect(lambda _i, r=r: self._update_row(r))
            self.table.setCellWidget(r, 4, combo)
            self.refs.append(combo)
            sp = QDoubleSpinBox(minimum=-1e8, maximum=1e8, decimals=3)
            sp.setToolTip(tr("Ajouté aux temps de cette observation (corrige un « time offset » faux)"))
            sp.valueChanged.connect(lambda _v, r=r: self._update_row(r))
            self.table.setCellWidget(r, 5, sp)
            self.shifts.append(sp)
        for r in range(n):
            self._update_row(r, first=True)
        self.table.resizeColumnsToContents()
        hh.setSectionResizeMode(1, QHeaderView.Interactive)          # noms longs : largeur bornée (infobulle)
        hh.resizeSection(1, min(hh.sectionSize(1), 230))
        l2.addWidget(self.table, 1)
        lay.addWidget(g2, 1)

        form = QFormLayout()
        self.name = QLineEdit(project.name or "BORIS")
        form.addRow(tr("Nom de la piste"), self.name)
        lay.addLayout(form)
        note = QLabel(tr("États BORIS (START / STOP) → événements (début, fin) ; événements ponctuels → marqueurs. "
                         "Temps BORIS = temps dans la vidéo + « time offset ». Fichiers enregistrés dans le dossier "
                         "Events (à côté du .exp), avec l’éthogramme et l’offset importé en en-tête. Offset faux : "
                         "colonne Décalage, ou après import Scorage > Décaler les temps de la piste active…"))
        note.setWordWrap(True)
        note.setStyleSheet(css("color:#7f88b5;"))
        lay.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    # ------------------------------------------------------------------
    def mapper(self, r):
        return TimeMapper(self.pj.observations[r], self.rec, self.refs[r].currentData(), self.shifts[r].value(),
                          self.utc.value())

    def _update_all(self, *_a):
        for r in range(len(self.pj.observations)):
            self._update_row(r)

    def _update_row(self, r, first=False):
        o, rec = self.pj.observations[r], self.rec
        tm = self.mapper(r)
        self.table.setItem(r, 3, _ro(tm.offset_text()))
        ok = [x for x in (tm(e[0]) for e in o.events) if x is not None]
        inside = [x for x in ok if 0 <= x <= rec.duration]
        self.table.setItem(r, 6, _ro(_dt(rec, min(ok) if ok else None)))
        if not o.events:
            status, good = tr("aucun événement"), False
        elif not inside:
            status, good = tr("hors de l’enregistrement"), False
        else:
            status, good = f"✓ {len(inside)}/{len(o.events)} {tr('dans l’enregistrement')}", True
        if tm.ref == "rec":
            status += "  · " + tr("pas d’offset absolu : temps comptés depuis le début de l’enregistrement")
        it = _ro(status, status)
        if tm.ref == "rec" and good:
            it.setForeground(Qt.darkYellow)
        self.table.setItem(r, 7, it)
        if first:
            self.checks[r].setChecked(good and tm.ref == "epoch")

    def selected(self):
        return [r for r, cb in enumerate(self.checks) if cb.isChecked()]

    def plan(self):
        return [(self.pj.observations[r], self.mapper(r)) for r in self.selected()]

    def _ok(self):
        if not self.selected():
            QMessageBox.information(self, self.windowTitle(), tr("Cochez au moins une observation."))
            return
        self.accept()


def save_ethogram_presets(project, name):
    """Éthogramme -> préréglages d'états (événements : comportements State ; marqueurs : Point)."""
    from snoopy.plugin import save_states_preset
    saved = []
    for kind, bkind in (("Event", STATE), ("Marker", POINT)):
        st = behavior_states(project, bkind)
        if st:
            save_states_preset(kind, name, st)
            saved.append(kind)
    return saved


def import_boris_dialog(sc, parent=None):
    """Point d'entrée du menu : choisir le .boris, régler l'import, créer les pistes."""
    from PySide6.QtWidgets import QFileDialog
    from .project import import_boris
    rec = sc.ctx.rec
    if rec is None:
        return []
    path, _ = QFileDialog.getOpenFileName(parent, tr("Importer un projet BORIS"),
                                          os.path.dirname(rec.path) if rec.path else "",
                                          "BORIS (*.boris *.boris.gz *.json);;" + tr("Tous les fichiers") + " (*)")
    if not path:
        return []
    try:
        pj = read_boris(path)
    except Exception as e:                       # noqa: BLE001
        QMessageBox.critical(parent, tr("Importer un projet BORIS"), f"{os.path.basename(path)} :\n{e}")
        return []
    d = ImportBorisDialog(pj, rec, parent)
    if d.exec() != QDialog.Accepted:
        return []
    name = d.name.text().strip() or "BORIS"
    try:
        tracks, stats = import_boris(rec, pj, d.plan(), name=name)
    except OSError as e:
        QMessageBox.critical(parent, tr("Importer un projet BORIS"), str(e))
        return []
    if d.save_presets.isChecked():
        save_ethogram_presets(pj, name)
    rec._tracks_meta_changed = True
    sc.ctx.tracksChanged.emit()
    if tracks:
        sc.set_active(tracks[0])
    msg = (f"BORIS : {stats['states']} {tr('événement(s)')}, {stats['points']} {tr('marqueur(s)')} → "
           + ", ".join(os.path.relpath(t.path, os.path.dirname(rec.path)) for t in tracks))
    extra = []
    if stats["outside"]:
        extra.append(f"{stats['outside']} {tr('hors de l’enregistrement (ignorés)')}")
    if stats["unpaired"]:
        extra.append(f"{stats['unpaired']} {tr('état(s) sans STOP, fermé(s) en fin d’observation')}")
    sc.ctx.status.emit(msg + (" — " + ", ".join(extra) if extra else ""))
    if extra:
        QMessageBox.information(parent, tr("Importer un projet BORIS"), msg + "\n\n" + "\n".join(extra))
    return tracks
