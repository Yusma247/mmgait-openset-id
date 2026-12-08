"""Every path in this project is derived from where this file sits.

Layout expected one level above `code/`:

    <project>/
        mmGait10/            raw dataset (point_clouds/, spectrograms/)
        mmGait10_v2.zip      original archive
        prepared_64pts.npz   built by prep.py
        code/                this folder
        figures/
        results/

Move the whole project folder anywhere and nothing needs editing.
"""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

RAW = PROJECT / "mmGait10"
POINT_CLOUDS = RAW / "point_clouds"
SPECTROGRAMS = RAW / "spectrograms"
ZIP = PROJECT / "mmGait10_v2.zip"
PREPARED = PROJECT / "prepared_64pts.npz"

FIGURES = PROJECT / "figures"
RESULTS = PROJECT / "results"
RUNS = RESULTS / "runs"
RUNS_XS = RESULTS / "runs_xs"
RUNS_XR = RESULTS / "runs_xr"
RUNS_MP = RESULTS / "runs_mp"
RUNS_MP_ARCH = RESULTS / "runs_mp_arch"

# people-gait (Meng et al., AAAI 2020) - cross-dataset generalisation check, not part
# of the main mmGait10 pipeline. https://github.com/mmGait/people-gait
PEOPLE_GAIT = PROJECT / "people-gait-master"
PG_PREPARED = PROJECT / "prepared_peoplegait_64pts.npz"
# multi-person pipeline (mp_*.py): raw uncentred frames, 5 channels, gap-split
PG_RAW_SINGLE = PROJECT / "prepared_pg_raw_single.npz"
PG_RAW_MULTI = PROJECT / "prepared_pg_raw_multi.npz"
PG_TRACKS = PROJECT / "prepared_pg_tracks.npz"

for _d in (FIGURES, RESULTS, RUNS, RUNS_XS, RUNS_XR, RUNS_MP, RUNS_MP_ARCH):
    _d.mkdir(parents=True, exist_ok=True)


def require(p, what):
    if not Path(p).exists():
        raise SystemExit(
            f"Cannot find {what} at:\n  {p}\n"
            f"Expected it under the project root {PROJECT}. "
            f"See the layout in code/paths.py."
        )
    return Path(p)
