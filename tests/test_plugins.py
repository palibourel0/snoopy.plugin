"""Vérifications communes à tous les plugins du dépôt (chaque plugin a en plus ses propres
tests dans <plugin>/tests/) :

1. il n'importe de SnooPy que l'API publique `snoopy.plugin` (le reste peut changer) ;
2. SnooPy le charge et l'active sans erreur (même chargement que dans SnooPy)."""
import ast
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = {"tests", "test", "docs", "doc", "__pycache__"}


def repo_plugins():
    """Plugins du dépôt : dossiers avec __init__.py (ou fichiers .py) à la racine."""
    out = []
    for name in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, name)
        if name.startswith(("_", ".")) or name in SKIP:
            continue
        if os.path.isfile(os.path.join(p, "__init__.py")):
            out.append(name)
        elif name.endswith(".py") and name not in ("conftest.py", "setup.py") and not name.startswith("test_"):
            out.append(name[:-3])
    return out


PLUGINS = repo_plugins()


def _files(name):
    """Fichiers du plugin (pas ses tests : ils peuvent fabriquer des .exp avec l'interne de SnooPy)."""
    p = os.path.join(ROOT, name)
    if os.path.isdir(p):
        for d, dirs, files in os.walk(p):
            dirs[:] = [x for x in dirs if x not in SKIP]
            yield from (os.path.join(d, f) for f in files if f.endswith(".py"))
    else:
        yield p + ".py"


@pytest.mark.skipif(not PLUGINS, reason="aucun plugin dans le dépôt")
@pytest.mark.parametrize("name", PLUGINS or ["-"])
def test_imports_only_public_api(name):
    bad = []
    for path in _files(name):
        for node in ast.walk(ast.parse(open(path, encoding="utf-8").read(), path)):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                mods = [node.module or ""]
            for m in mods:
                internal = m.startswith("snoopy.") and m != "snoopy.plugin" and not m.startswith("snoopy.plugins.")
                if m == "snoopy" or internal:
                    bad.append(f"{os.path.relpath(path, ROOT)}:{node.lineno}: {m}")
    assert not bad, "importer seulement snoopy.plugin (demander l'ajout à l'API si besoin) :\n" + "\n".join(bad)


@pytest.mark.skipif(not PLUGINS, reason="aucun plugin dans le dépôt")
def test_plugins_load_in_snoopy(tmp_path, monkeypatch):
    from snoopy.gui.pluginmanager import PluginManager

    class Ctx:
        rec = None
        selected = []
        scoring = None

    monkeypatch.setenv("SNOOPY_PLUGIN_PATH", ROOT)
    monkeypatch.setenv("APPDATA", str(tmp_path))          # pas les plugins installés sur ce PC
    m = PluginManager(Ctx())
    m.load_all(disabled=set())
    mine = [i for i in m.infos if i.source == "user"]
    errors = {i.id: i.error for i in mine if i.state != "active"}
    assert not errors, "\n\n".join(f"{k} :\n{v}" for k, v in errors.items())
    assert len(mine) >= len(PLUGINS)
