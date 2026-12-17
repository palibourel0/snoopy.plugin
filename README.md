# snoopy.plugin

Plugins for [SnooPy](https://github.com/palibourel0/SnooPy) developed outside the software:
work in progress, or specific to a project or a lab. Plugins useful to everyone ship with
SnooPy itself (`snoopy/plugins/`).

Full guide to writing a plugin: `docs/PLUGINS.md` in the SnooPy repository.

## Plugins

| Plugin | What it does | Version | API | Tested with SnooPy |
|---|---|---|---|---|
| `tdr` | File ▸ Import signals ▸ Add TDR data (depth, temperature) to an .exp: the TDR logger's CSV is converted to .bin, as a new acquisition group placed by the CSV time (UTC by default) | 1.2 | 1 | 0.9.6 + API add_signal_group |
| `videosignals` | Tools ▸ Movement in the video: movement (% of moving pixels) in zones drawn on the image of a camera, added to the .exp as a new acquisition group; time bar to cut the video into segments, zones moved from one segment to the next (camera moved), segments left out or added later to the same group; preview on an excerpt; the group is linked to its camera and follows its later resyncs (same group, link: SnooPy > 0.9.8; before: synchronise the video first) | 1.3 | 1 | 0.9.8 (required: earlier versions cannot read time files) |
| `unsupervised` | **Prototype.** Tools ▸ Unsupervised scoring: states found without manual scoring nor threshold (EEG, EMG, accelerometer, pulse; PCA or UMAP, Gaussian mixture), new hypnogram + hypnodensity tracks; requires the built-in `autoscore` plugin; up to SnooPy 0.9.8 it ships with SnooPy (do not install it there) | 1.0 | 1 | source of 2026-12-16 |
| `boris` | Scoring ▸ Import ▸ BORIS project (.boris) / BORIS events (.csv): behaviours coded in BORIS as event and marker tracks (ethogram, time offset, several files at once); up to SnooPy 0.9.8 it ships with SnooPy (do not install it there) | 1.0 | 1 | source of 2026-12-16 |
| `heartrate` | **Beta.** Tools ▸ Heart rate (ECG, beta): R peaks of an ECG channel (either polarity, T wave and 50 Hz filtered out; heart rate limits to set for the animal), preview on the displayed window; heart rate (bpm, 4 Hz) added to the .exp as a new acquisition group, R peaks as an optional marker track; no rate where the ECG is too noisy | 0.1 beta | 1 | source of 2026-12-17 |

`imu3d` (3D orientation) has shipped with SnooPy since 2026-12-08 (`snoopy/plugins/imu3d/`):
a copy installed from this repository should be uninstalled (Tools ▸ Manage plugins… ▸ Uninstall).

## Installing a plugin

In SnooPy: **Tools ▸ Manage plugins… ▸ Install a plugin (.zip)…** (Tools ▸ Plugins… up to 0.9.8), then choose:

- the archive of this repository (GitHub ▸ **Code ▸ Download ZIP**): SnooPy lets you pick the
  plugin to install, or all of them;
- or the `.zip` of a single plugin (its folder).

Restart SnooPy. The plugin appears in that window (enabled, disabled, or in error with the
full message). A version already installed is kept in `%APPDATA%\SnooPy\plugins_backup\`.
To update a plugin, install the new `.zip`: no need to uninstall first.

Plugins work with `SnooPy.exe` if they only use the libraries it contains (numpy, scipy,
scikit-learn, umap-learn, numba, PySide6, pyqtgraph, PyOpenGL, h5py). Otherwise, run SnooPy
from Python, in an environment where the library is installed (see the plugin's
`requirements.txt`).

## Developing

Clone this repository **next to** SnooPy:

```
D:\Python\SnooPy          (SnooPy repository)
D:\Python\snoopy.plugin   (this repository)
```

Run SnooPy with the plugins of this repository, without copying anything (conda environment
`pysleep`):

```powershell
cd D:\Python\SnooPy
$env:SNOOPY_PLUGIN_PATH = "D:\Python\snoopy.plugin"; python -m snoopy
```

Tests (all plugins):

```powershell
python -m pytest D:\Python\snoopy.plugin
```

### New plugin

1. Copy `docs/plugin_template/` to the root of this repository under a new name (lowercase,
   no space: `spindles/`), change `id`, `name`, `author`, `description`.
2. Suggested layout:
   ```
   spindles/
       __init__.py       the Plugin class: metadata + activate() (declarations only)
       compute.py        the computations, without GUI: testable on their own
       dialog.py         the windows (PySide6), imported only when needed
       tests/            pytest tests (test_*.py)
       requirements.txt  only if a library missing from SnooPy.exe is needed
   ```
3. Add a row to the "Plugins" table above.

### Rules

- **Import only `snoopy.plugin`** from SnooPy (`tests/test_plugins.py` checks it). The rest of
  SnooPy is internal and may change. If a function is missing, add it to SnooPy's API
  (`snoopy/plugin.py`) rather than importing internal code.
- Never modify the user's data: a plugin creates NEW tracks or NEW files.
- Names written into files in English, without abbreviation; GUI labels translated
  (`translations`).
- Long computations in a worker thread, with progress and Cancel.
- Documentation and messages in English.

### Automatic tests

On every push and every Monday, GitHub Actions runs the tests against the latest SnooPy
(`.github/workflows/tests.yml`): a SnooPy change that breaks a plugin is reported. If the
SnooPy repository is private, store a read token in this repository's secrets as
`SNOOPY_TOKEN`.

### Moving a plugin into SnooPy

A mature plugin useful to everyone: move its folder into SnooPy's `snoopy/plugins/` and add it
to the `BUILTIN` list (it will then be included in `SnooPy.exe`).
