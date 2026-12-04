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
"""
import os
import zipfile

import paths

OUT = paths.PROJECT / "mmgait10_colab.zip"
INCLUDE = ["code", "prepared_peoplegait_64pts.npz", "results"]

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for item in INCLUDE:
        src = paths.PROJECT / item
        if src.is_file():
            z.write(src, arcname=item)
            continue
        for root, _dirs, files in os.walk(src):
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, paths.PROJECT).replace(os.sep, "/")
                z.write(full, arcname=rel)

print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")
with zipfile.ZipFile(OUT) as z:
    names = z.namelist()
    print(f"{len(names)} entries, e.g.: {names[:3]}")
    assert all("\\" not in n for n in names), "backslash leaked into an entry name"
    assert any(n == "code/data.py" for n in names), "code/data.py missing from the zip"
print("looks correct: forward-slash paths, code/ nests properly.")
