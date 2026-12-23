"""Build mmgait10_colab.zip for upload to Google Drive (see code/colab_training.ipynb).

PowerShell's Compress-Archive writes zip entry names with backslash path separators
(e.g. "code\\data.py"). That's off-spec -- the ZIP format wants forward slashes -- and
Python's zipfile.extractall() does NOT convert them on Linux: it creates a single file
literally named "code\\data.py" sitting flat in the target directory, not a nested
code/data.py. That silently breaks extraction on Colab's Linux runtime (no "code"
directory ever gets created, so %cd into it fails, and scripts/modules "don't exist"
even though the zip clearly contains them). Building the zip with Python's zipfile
module directly, forcing forward slashes, avoids this regardless of the host OS.

Run from anywhere; writes <project_root>/mmgait10_colab.zip.
With --mp: writes <project_root>/mmgait10_mp_colab.zip for code/colab_multiperson.ipynb
(code + tracked person-frames from mp_scenes.py + results/runs_mp).
"""
import argparse
import os
import zipfile

import paths

_ap = argparse.ArgumentParser()
_ap.add_argument("--mp", action="store_true", help="multi-person bundle (code + data)")
_ap.add_argument("--mp-fused", action="store_true", help="fused-radar data only (mmgait10_mp_fused.zip)")
_ap.add_argument("--mp-stack", action="store_true", help="frame-stacked data only (mmgait10_mp_stack.zip, mp_stack.py)")
_ap.add_argument("--mp-data", action="store_true",
                 help="multi-person DATA only (upload once; the notebook gets code from GitHub)")
_A = _ap.parse_args()
if _A.mp_stack:
    OUT = paths.PROJECT / "mmgait10_mp_stack.zip"
    INCLUDE = sorted(p.name for p in paths.PROJECT.glob("prepared_pg_tracks_stack*_*.npz"))
    if not INCLUDE:
        raise SystemExit("no prepared_pg_tracks_stack*_<band>.npz: run mp_stack.py first")
elif _A.mp_fused:
    OUT = paths.PROJECT / "mmgait10_mp_fused.zip"
    INCLUDE = ["prepared_pg_tracks_fused.npz"] + (["prepared_pg_tracks_fused128.npz"]   # 128-point build, if made
                                                  if (paths.PROJECT / "prepared_pg_tracks_fused128.npz").exists() else [])
elif _A.mp_data:
    OUT = paths.PROJECT / "mmgait10_mp_data.zip"
    INCLUDE = ["prepared_pg_tracks_full.npz", "prepared_pg_tracks_simple.npz"]
    for _f in INCLUDE:
        paths.require(paths.PROJECT / _f, f"{_f} (run mp_scenes.py)")
elif _A.mp:
    OUT = paths.PROJECT / "mmgait10_mp_colab.zip"
    INCLUDE = ["code", "prepared_pg_tracks_full.npz", "prepared_pg_tracks_simple.npz",
               "results/runs_mp"]
    for _f in INCLUDE[1:3]:
        paths.require(paths.PROJECT / _f, f"{_f} (run mp_scenes.py)")
else:
    OUT = paths.PROJECT / "mmgait10_colab.zip"
    INCLUDE = ["code", "prepared_peoplegait_64pts.npz", "results"]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        src = paths.PROJECT / item
        if src.is_file():
            z.write(src, arcname=item,
                    compress_type=zipfile.ZIP_STORED if item.endswith(".npz") else zipfile.ZIP_DEFLATED)
            continue
        for root, _dirs, files in os.walk(src):
            if "__pycache__" in root:
                continue
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, paths.PROJECT).replace(os.sep, "/")
                z.write(full, arcname=rel)

print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")
with zipfile.ZipFile(OUT) as z:
    names = z.namelist()
    print(f"{len(names)} entries, e.g.: {names[:3]}")
    assert all("\\" not in n for n in names), "backslash leaked into an entry name"
    if not (_A.mp_data or _A.mp_fused or _A.mp_stack):
        assert any(n == "code/data.py" for n in names), "code/data.py missing from the zip"
print("looks correct: forward-slash paths, code/ nests properly.")
