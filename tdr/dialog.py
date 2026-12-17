"""Fichier ▸ Importer des signaux ▸ Ajouter des données TDR à un .exp : choix du .exp et du
CSV, voies à importer (nom, unité), fuseau des heures du CSV, période gardée ; aperçu de
la place dans le temps, refus et avertissements avant d'écrire."""
from __future__ import annotations

import os

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from .importer import DEFAULT_GROUP, plan_tdr, write_tdr
from .reader import read_tdr_csv
from snoopy.plugin import css, fmt_duration, tr


class TdrImportDialog(QDialog):
    def __init__(self, exp_path="", parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Ajouter des données TDR à un .exp"))
        self.settings = QSettings("SnooPy", "SnooPy")
        self.data = None                    # TdrData lu
        self.plan = None
        self.result = None                  # (enregistrement, sauvegarde, nb de fichiers d'hypnogramme)
        self.before_apply = None            # appelé avant d'écrire (False : abandon)

        self.exp = QLineEdit(exp_path)
        self.csv = QLineEdit()
        b_exp, b_csv = QPushButton("…"), QPushButton("…")
        b_exp.clicked.connect(self._pick_exp)
        b_csv.clicked.connect(self._pick_csv)
        self.exp.editingFinished.connect(self._exp_changed)
        self.csv.editingFinished.connect(self._read_csv)

        def row(edit, btn):
            h = QHBoxLayout()
            h.addWidget(edit, 1)
            h.addWidget(btn)
            return h
        self.utc = QDoubleSpinBox()
        self.utc.setRange(-14, 14)
        self.utc.setSingleStep(0.5)
        self.utc.setDecimals(2)
        self.utc.setPrefix("UTC ")
        self.utc.setToolTip(tr("Fuseau des heures écrites dans le CSV (par défaut UTC 0 : l'horloge du TDR "
                               "est en temps universel ; mettre le fuseau de l'enregistrement si elle était "
                               "réglée en heure locale)"))
        self.utc.valueChanged.connect(self._refresh)
        self.crop = QCheckBox(tr("Seulement pendant l'enregistrement"))
        self.crop.setToolTip(tr("Ne garder que les mesures comprises entre le début et la fin de l'enregistrement "
                                "(sinon tout le CSV : l'enregistrement peut s'allonger)"))
        self.crop.toggled.connect(self._refresh)
        self.group_name = QLineEdit()
        self.group_name.setPlaceholderText(DEFAULT_GROUP)
        self.group_name.setToolTip(tr("Nom du nouveau groupe d'acquisition (modifiable ensuite dans "
                                      "Fichier ▸ Informations sur l'enregistrement)"))
        self.group_name.editingFinished.connect(self._refresh)

        form = QFormLayout()
        form.addRow(tr("Enregistrement (.exp)"), row(self.exp, b_exp))
        form.addRow(tr("Fichier TDR (.csv)"), row(self.csv, b_csv))
        form.addRow(tr("Fuseau des heures du CSV"), self.utc)
        form.addRow(tr("Nom du nouveau groupe"), self.group_name)
        form.addRow("", self.crop)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels([tr("Colonne du CSV"), tr("Nom de la voie"), tr("Unité")])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.itemChanged.connect(lambda _it: self._refresh())
        self.place = QLabel()
        self.place.setWordWrap(True)
        self.place.setStyleSheet(css("color:#7aa2f7;"))

        self.err = QLabel()
        self.err.setWordWrap(True)
        self.err.setStyleSheet(css("color:#f7768e;"))
        self.warn = QLabel()
        self.warn.setWordWrap(True)
        self.warn.setStyleSheet(css("color:#e0af68;"))
        note = QLabel(tr("Le CSV n'est pas modifié. Ses mesures sont écrites dans de nouveaux fichiers .bin "
                         "(dossier Signals, à côté du .exp), dans un nouveau groupe d'acquisition placé d'après l'heure "
                         "du CSV. Une copie du .exp est gardée (.before_append_….bak).") + " "
                      + tr("Un décalage d'horloge entre enregistreurs se corrige ensuite par le recalage du "
                           "groupe (navigateur : le déverrouiller puis glisser sa ligne)."))
        note.setWordWrap(True)
        note.setStyleSheet(css("color:#808080;"))

        bb = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.b_ok = bb.addButton(tr("Ajouter au .exp"), QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self._do)
        bb.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.summary)
        lay.addWidget(self.table)
        lay.addWidget(self.place)
        lay.addWidget(self.err)
        lay.addWidget(self.warn)
        lay.addWidget(note)
        lay.addWidget(bb)
        self.resize(720, 560)
        self._exp_changed()

    # ------------------------------------------------------------------
    def _exp_changed(self):
        self._refresh()                 # fuseau du CSV : UTC 0 par défaut (horloge du TDR en temps universel)

    def _pick_exp(self):
        p, _ = QFileDialog.getOpenFileName(self, tr("Enregistrement (.exp)"),
                                           self.exp.text() or self.settings.value("last_dir", ""), "EXP (*.exp)")
        if p:
            self.exp.setText(p)
            self._exp_changed()

    def _pick_csv(self):
        start = os.path.dirname(self.csv.text()) or self.settings.value("plugins/tdr/dir", "") \
            or os.path.dirname(self.exp.text())
        p, _ = QFileDialog.getOpenFileName(self, tr("Fichier TDR (.csv)"), start,
                                           tr("CSV (*.csv *.txt);;Tous (*.*)"))
        if p:
            self.settings.setValue("plugins/tdr/dir", os.path.dirname(p))
            self.csv.setText(p)
            self._read_csv()

    def _read_csv(self):
        p = self.csv.text().strip()
        if self.data is not None and os.path.normcase(self.data.path) == os.path.normcase(os.path.abspath(p)):
            return
        self.data = None
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.blockSignals(False)
        if p and os.path.isfile(p):
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self.data = read_tdr_csv(p)
            except Exception as e:      # noqa: BLE001
                self._csv_error = f"{os.path.basename(p)} : {e}"
            else:
                self._csv_error = ""
            finally:
                QApplication.restoreOverrideCursor()
        else:
            self._csv_error = tr("Fichier introuvable") if p else ""
        if self.data is not None:
            self.table.blockSignals(True)
            for c in self.data.columns:
                r = self.table.rowCount()
                self.table.insertRow(r)
                it = QTableWidgetItem(c.source)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked)
                self.table.setItem(r, 0, it)
                self.table.setItem(r, 1, QTableWidgetItem(c.name))
                self.table.setItem(r, 2, QTableWidgetItem(c.unit))
            self.table.blockSignals(False)
        self._refresh()

    def _channels(self):
        out = []
        for r in range(self.table.rowCount()):
            if self.table.item(r, 0).checkState() == Qt.Checked:
                out.append((r, self.table.item(r, 1).text(), self.table.item(r, 2).text()))
        return out

    def _refresh(self, *_):
        self.plan = None
        d = self.data
        errs, warns = [], []
        if getattr(self, "_csv_error", ""):
            errs.append(self._csv_error)
        if d is not None:
            t0, t1 = d.times[0], d.times[-1]
            self.summary.setText(
                f"{d.n:,} {tr('mesures')} · {d.fs:g} Hz · {str(t0)[:19].replace('T', ' ')} → "
                f"{str(t1)[:19].replace('T', ' ')} ({tr('heure du CSV')}) · "
                f"{len(d.runs)} {tr('morceau(x)')}".replace(",", " "))
        else:
            self.summary.setText("")
        exp = self.exp.text().strip()
        if exp and not os.path.isfile(exp):
            errs.append(tr("Fichier .exp introuvable"))
        elif exp and d is not None:
            try:
                self.plan = plan_tdr(exp, d, self.utc.value(), self.group_name.text().strip(),
                                     self._channels(), self.crop.isChecked())
                errs += self.plan.errors
                warns += self.plan.warnings
            except Exception as e:      # noqa: BLE001
                errs.append(f"{tr('Enregistrement illisible')} : {e}")
        pl = self.plan
        if pl is not None and pl.parts:
            txt = (f"{tr('Groupe')} « {pl.group} » : {pl.start:%d/%m/%Y %H:%M:%S} → {pl.end:%d/%m/%Y %H:%M:%S} "
                   f"({fmt_duration(round((pl.end - pl.start).total_seconds()))}, {len(pl.parts)} .bin)")
            if pl.rec_span is not None:
                a, b = pl.rec_span
                txt += f"\n{tr('Enregistrement')} : {a:%d/%m/%Y %H:%M:%S} → {b:%d/%m/%Y %H:%M:%S}"
            self.place.setText(txt)
        else:
            self.place.setText("")
        self.place.setVisible(bool(self.place.text()))
        self.err.setText("\n".join(errs))
        self.err.setVisible(bool(errs))
        self.warn.setText("\n".join(warns))
        self.warn.setVisible(bool(warns))
        self.b_ok.setEnabled(bool(pl and pl.ok))

    def _do(self):
        if not (self.plan and self.plan.ok):
            return
        if self.plan.warnings and QMessageBox.question(
                self, tr("Ajouter au .exp"), "\n".join(self.plan.warnings) + "\n\n" + tr("Continuer ?")) \
                != QMessageBox.Yes:
            return
        if self.before_apply is not None and not self.before_apply():
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.result = write_tdr(self.plan)
        except Exception as e:      # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, tr("Ajouter au .exp"), str(e))
            return
        QApplication.restoreOverrideCursor()
        self.accept()
