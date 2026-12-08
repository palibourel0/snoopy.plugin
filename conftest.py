"""Tests des plugins : trouve le code de SnooPy (dossier voisin ../SnooPy, ou SNOOPY_SRC).

Ce fichier n'est pas un plugin : SnooPy ignore conftest.py, setup.py, test_*.py et le
dossier tests/ quand il parcourt un dossier de plugins.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SNOOPY_SRC = os.environ.get("SNOOPY_SRC") or os.path.join(os.path.dirname(HERE), "SnooPy")

if not os.path.isfile(os.path.join(SNOOPY_SRC, "snoopy", "plugin.py")):
    raise RuntimeError(f"SnooPy introuvable dans {SNOOPY_SRC} : cloner SnooPy à côté de ce dépôt, "
                       "ou indiquer son dossier dans la variable SNOOPY_SRC")
sys.path.insert(0, SNOOPY_SRC)
sys.path.insert(0, HERE)                 # import des plugins par leur nom : `from spindles import compute`
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
