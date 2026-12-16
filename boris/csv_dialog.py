"""Scoring ▸ Importer ▸ Événements BORIS (.csv) : export « aggregated events » de BORIS
avec heures absolues. États -> une piste d'événements, événements ponctuels -> une piste
de marqueurs (nouvelle ou existante : les états de même nom sont réutilisés)."""
from __future__ import annotations

import os

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHeaderView, QLabel,
                               QLineEdit, QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from .csvrows import behaviors, import_rows, merge_boris_csv, read_boris_csv
from snoopy.plugin import EventTrack, MarkerTrack
from snoopy.plugin import tr
from snoopy.plugin import css


class BorisCsvDialog(QDialog):
    def __init__(self, scoring, data, parent=None):
        super().__init__(parent)
        self.sc, self.data, self.rec = scoring, data, scoring.ctx.rec
        self.setWindowTitle(tr("Importer des événements BORIS (.csv)"))
        rows = data.rows
        files = data.files()
        tz = self.rec.start.tzinfo
        inside = sum(1 for r in rows if 0 <= (r.start.replace(tzinfo=tz) - self.rec.start).total_seconds()
                     <= self.rec.duration)
        if len(files) == 1:
            head = f"<b>{os.path.basename(files[0])}</b>"
        else:
            per = data.per_file or [(p, 0) for p in files]
            head = (f"<b>{len(files)} {tr('fichiers')}</b> → {tr('mêmes pistes')} : "
                    + ", ".join(f"{os.path.basename(p)} ({n})" for p, n in per))
            if data.duplicates:
                head += f"<br>{data.duplicates} {tr('ligne(s) en double entre fichiers (gardées une fois)')}"
        info = QLabel(f"{head}<br>"
                      f"{len(rows)} {tr('événements')} · {tr('du')} {rows[0].start:%d/%m/%Y %H:%M:%S} "
                      f"{tr('au')} {rows[-1].stop:%d/%m/%Y %H:%M:%S}<br>"
                      f"{tr('Heures')} : « {data.time_column} » · {inside} {tr('dans l enregistrement')}"
                      if rows else head + "<br>" + tr("Aucun événement daté dans ce fichier."))
        info.setWordWrap(True)
        info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.bs = behaviors(data)
        nfiles = {}
        for r in rows:
            nfiles.setdefault((r.behavior, r.kind), set()).add(r.file)
        cols = [tr("Comportement"), tr("Type"), tr("Nombre"), tr("Touche"), tr("Description")]
        if len(files) > 1:
            cols.insert(3, tr("Fichiers"))
        self.table = QTableWidget(len(self.bs), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        for i, (name, kind, n, key, desc, _cat) in enumerate(self.bs):
            it = QTableWidgetItem(name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked)
            self.table.setItem(i, 0, it)
            vals = [tr("état (durée)") if kind == "STATE" else tr("ponctuel"), str(n), key, desc]
            if len(files) > 1:
                fs = sorted(nfiles.get((name, kind), ()))
                vals.insert(2, f"{len(fs)}/{len(files)}")
            for c, v in enumerate(vals, 1):
                cell = QTableWidgetItem(v)
                if len(files) > 1 and c == 3:
                    cell.setToolTip("\n".join(sorted(nfiles.get((name, kind), ()))))
                self.table.setItem(i, c, cell)
        stem = _common_stem(files)

        def target(kind, cls, default_name):
            cb = QComboBox()
            cb.addItem(tr("Nouvelle piste"), "new")
            for t in self.rec.tracks:
                if isinstance(t, cls):
                    cb.addItem(f"{tr('Ajouter à')} « {t.name} »", t)
            cb.addItem(tr("Ne pas importer"), None)
            name = QLineEdit(default_name)
            cb.currentIndexChanged.connect(lambda *_: name.setEnabled(cb.currentData() == "new"))
            if not any(b[1] == kind for b in self.bs):
                cb.setCurrentIndex(cb.count() - 1)
            return cb, name
        self.ev_cb, self.ev_name = target("STATE", EventTrack, stem)
        self.mk_cb, self.mk_name = target("POINT", MarkerTrack, stem + " markers")
        form = QFormLayout()
        form.addRow(tr("États (avec durée) →"), self.ev_cb)
        form.addRow(tr("Nom de la nouvelle piste"), self.ev_name)
        form.addRow(tr("Événements ponctuels →"), self.mk_cb)
        form.addRow(tr("Nom de la nouvelle piste"), self.mk_name)
        hint = QLabel(tr("Heures du fichier = heures de l'enregistrement (même fuseau). Dans une piste existante, "
                         "un comportement de même nom réutilise son état ; sinon un état est créé avec la touche et "
                         "la description de l'éthogramme. Ctrl+Z annule ; Ctrl+S enregistre."))
        hint.setWordWrap(True)
        hint.setStyleSheet(css("color:#565f89;"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText(tr("Importer"))
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(info)
        lay.addWidget(self.table, 1)
        lay.addLayout(form)
        lay.addWidget(hint)
        lay.addWidget(bb)
        self.resize(760, 520)

    def _ok(self):
        from snoopy.plugin import new_event_track, new_marker_track
        keep = {(self.bs[i][0], self.bs[i][1]) for i in range(self.table.rowCount())
                if self.table.item(i, 0).checkState() == Qt.Checked}
        rec, sc = self.rec, self.sc
        ev, mk = self.ev_cb.currentData(), self.mk_cb.currentData()
        existing = [t for t in (ev, mk) if isinstance(t, (EventTrack, MarkerTrack))]
        if existing:
            sc._snapshot_many(existing)                  # Ctrl+Z rend les pistes d'avant
        if ev == "new":
            ev = new_event_track(rec, self.ev_name.text().strip() or "BORIS", [], allow_overlap=True)
        if mk == "new":
            mk = new_marker_track(rec, self.mk_name.text().strip() or "BORIS markers", [])
        st = import_rows(rec, self.data, ev, mk, keep)
        for t in (ev, mk):                               # piste neuve restée vide : on la retire
            if isinstance(t, (EventTrack, MarkerTrack)) and t not in existing and \
                    not (getattr(t, "events", None) or getattr(t, "markers", None)):
                rec.tracks.remove(t)
        rec._tracks_meta_changed = True
        sc.ctx.tracksChanged.emit()
        sc.changed.emit()
        msg = f"{st['states']} {tr('états')}, {st['points']} {tr('événements ponctuels')} {tr('importés')}"
        if st.get("created"):
            msg += f" · {st['created']} {tr('définition(s) d état créée(s)')}"
        if len(self.data.files()) > 1:
            msg += f" · {len(self.data.files())} {tr('fichiers')}"
        if st["outside"]:
            msg += f" · {st['outside']} {tr('hors de l enregistrement (ignorés)')}"
        QMessageBox.information(self, self.windowTitle(), msg + "\n\n" + tr("Ctrl+S pour enregistrer les pistes."))
        self.accept()


def _common_stem(paths):
    """Nom proposé pour la piste : partie commune des noms de fichiers (sinon le 1er)."""
    stems = [os.path.splitext(os.path.basename(p))[0].split("_events")[0] for p in paths]
    s = os.path.commonprefix(stems).rstrip(" _-.") if len(stems) > 1 else stems[0]
    return s if len(s) >= 3 else (stems[0] or "BORIS")


def import_boris_csv_dialog(scoring, parent=None):
    """Un ou plusieurs exports BORIS (Ctrl / Maj + clic) importés dans les mêmes pistes."""
    if scoring.ctx.rec is None:
        return
    st = QSettings("SnooPy", "SnooPy")
    d = st.value("boris_csv_dir", os.path.dirname(scoring.ctx.rec.path))
    ps, _ = QFileDialog.getOpenFileNames(parent, tr("Importer des événements BORIS (.csv)"), d, "CSV (*.csv *.tsv)")
    if not ps:
        return
    st.setValue("boris_csv_dir", os.path.dirname(ps[0]))
    data, bad = [], []
    for p in ps:
        try:
            data.append(read_boris_csv(p))
        except Exception as e:      # noqa: BLE001
            bad.append(f"{os.path.basename(p)} : {e}")
    if bad:
        QMessageBox.warning(parent, tr("Importer des événements BORIS (.csv)"),
                            tr("Fichiers ignorés") + " :\n\n" + "\n".join(bad))
    if not data:
        return
    BorisCsvDialog(scoring, merge_boris_csv(data), parent).exec()
