# snoopy.plugin

Plugins pour [SnooPy](https://github.com/palibourel0/SnooPy) développés en dehors du
logiciel : en cours de développement, propres à un projet ou à un laboratoire. Les plugins
utiles à tous sont fournis avec SnooPy lui-même (`snoopy/plugins/`).

Guide complet pour écrire un plugin : `docs/PLUGINS.md` dans le dépôt SnooPy.

## Plugins

| Plugin | Ce qu'il fait | Version | API | SnooPy testé |
|---|---|---|---|---|
| `tdr` | Fichier ▸ Importer des signaux ▸ Ajouter des données TDR (profondeur, température) à un .exp : CSV d'enregistreur TDR converti en .bin, nouveau groupe d'acquisition placé d'après l'heure du CSV (UTC par défaut) | 1.1 | 1 | 0.9.6 + API add_signal_group |
| `imu3d` | Outils ▸ Orientation 3D (IMU) + panneau « Orientation 3D » : le logger en 3D au curseur, voies d'angles (Roll, Pitch, Heading, Tilt from vertical) par rapport à une position de référence (mise à plat) ; accéléromètre (+ magnétomètre), ou fusion avec le gyroscope (filtre de Mahony, calculé une fois en tâche de fond, mis en cache) ; modèle 3D importé (STL, OBJ ; aligné sur ses axes, orientation en degrés, couleur) | 0.4 | 1 | 0.9.6 + API add_combine (index), recording_state, cache_dir |

## Installer un plugin

Dans SnooPy : **Outils ▸ Plugins… ▸ Installer un plugin (.zip)…**, puis choisir :

- l'archive de ce dépôt (GitHub ▸ **Code ▸ Download ZIP**) : SnooPy propose de choisir le
  plugin à installer, ou tous ;
- ou le `.zip` d'un seul plugin (son dossier).

Relancer SnooPy. Le plugin apparaît dans Outils ▸ Plugins (actif, désactivé ou en erreur
avec le message complet). Une version déjà installée est gardée dans
`%APPDATA%\SnooPy\plugins_backup\`.

Les plugins fonctionnent avec `SnooPy.exe` s'ils n'utilisent que les bibliothèques qu'il
contient (numpy, scipy, scikit-learn, umap-learn, PySide6, pyqtgraph, h5py). Sinon,
lancer SnooPy depuis Python, dans un environnement où la bibliothèque est installée
(voir `requirements.txt` du plugin).

## Développer

Cloner ce dépôt **à côté** de SnooPy :

```
D:\Python\SnooPy          (dépôt SnooPy)
D:\Python\snoopy.plugin   (ce dépôt)
```

Lancer SnooPy avec les plugins du dépôt, sans rien copier (environnement conda `pysleep`) :

```powershell
cd D:\Python\SnooPy
$env:SNOOPY_PLUGIN_PATH = "D:\Python\snoopy.plugin"; python -m snoopy
```

Tests (tous les plugins) :

```powershell
python -m pytest D:\Python\snoopy.plugin
```

### Nouveau plugin

1. Copier `docs/plugin_template/` à la racine du dépôt sous un nouveau nom (minuscules,
   sans espace : `spindles/`), changer `id`, `name`, `author`, `description`.
2. Organisation conseillée :
   ```
   spindles/
       __init__.py       la classe Plugin : métadonnées + activate() (déclarations seulement)
       compute.py        les calculs, sans interface : testables seuls
       dialog.py         les fenêtres (PySide6), importées seulement quand on en a besoin
       tests/            tests pytest (test_*.py)
       requirements.txt  seulement si une bibliothèque absente de SnooPy.exe est nécessaire
   ```
3. Ajouter une ligne au tableau « Plugins » ci-dessus.

### Règles

- **Importer seulement `snoopy.plugin`** de SnooPy (`tests/test_plugins.py` le vérifie). Le
  reste de SnooPy est interne et peut changer. S'il manque une fonction, l'ajouter à l'API de
  SnooPy (`snoopy/plugin.py`) plutôt que d'importer l'interne.
- Ne jamais modifier les données de l'utilisateur : un plugin crée de NOUVELLES pistes ou de
  NOUVEAUX fichiers.
- Noms écrits dans les fichiers en anglais, sans abréviation ; libellés de l'interface traduits
  (`translations`).
- Calculs longs dans un fil d'exécution, avec progression et Annuler.

### Tests automatiques

À chaque push et chaque lundi, GitHub Actions lance les tests contre la dernière version de
SnooPy (`.github/workflows/tests.yml`) : un changement de SnooPy qui casse un plugin est
signalé. Si le dépôt SnooPy est privé, enregistrer un jeton de lecture dans les secrets de
ce dépôt sous le nom `SNOOPY_TOKEN`.

### Faire entrer un plugin dans SnooPy

Un plugin mûr et utile à tous : déplacer son dossier dans `snoopy/plugins/` de SnooPy et
l'ajouter à la liste `BUILTIN` (il sera inclus dans `SnooPy.exe`).
