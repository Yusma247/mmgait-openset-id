"""Read one raw people-gait CSV into clean, time-ordered, gap-split frames.

Fixes two issues found by mp_audit.py that pg_prep.py (kept unchanged so earlier
results stay reproducible) does not handle:
  - the frame counter restarts once near the top of most files (a short leftover
    burst precedes frame 1) while timestamps stay monotonic in file order, so
    frames are keyed by (segment, frame) in FILE ORDER, never sorted by frame no.;
  - the radar sometimes runs with no detections for seconds to minutes, so a
    recording is split into segments wherever consecutive frames are > GAP_S apart
    (otherwise a 3 s window could join moments minutes apart).

Returns uncentred points with 5 channels [x, y, z, doppler, intensity]; glitch
points use the same rule as pg_prep.py.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_RANGE_M = 10.0
MAX_SPEED_MS = 8.0
GAP_S = 1.0
COLS = ["frame", "nobj", "x", "y", "z", "dop", "inten", "yy", "mo", "dd", "hh", "mi", "ss"]
PAT = re.compile(r"(room\d)[/\\](\d)[/\\](\w+_route)[/\\](\w+_radar)[/\\]([\d_]+)\.csv$")


def parse_name(path):
    m = PAT.search(str(path))
    if not m:
        raise ValueError(f"not a people-gait csv path: {path}")
    return dict(room=m.group(1), n=int(m.group(2)), route=m.group(3), device=m.group(4),
                stem=m.group(5), ids=[int(s) for s in m.group(5).split("_")])


def read_frames(path, gap_s=GAP_S):
    """-> list of segments; each segment is (frames, times) where frames is a list
    of (n_i, 5) float32 arrays [x, y, z, doppler, intensity] and times (n_frames,)
    float64 seconds. Empty frames are absent (the radar reports no rows for them)."""
    d = pd.read_csv(path)
    d.columns = COLS
    d = d.dropna(subset=["frame", "x", "y", "z", "dop", "inten"])
    fr = d["frame"].to_numpy()
    seg = np.concatenate([[0], np.cumsum(np.diff(fr) < 0)])
    t = (d.dd * 86400 + d.hh * 3600 + d.mi * 60 + d.ss).to_numpy()
    ok = ((d[["x", "y", "z"]].abs() < MAX_RANGE_M).all(axis=1)
          & (d["dop"].abs() < MAX_SPEED_MS)).to_numpy()
    feat = d[["x", "y", "z", "dop", "inten"]].to_numpy(np.float32)[ok]
    key = (seg * 10**7 + fr)[ok]
    t = t[ok]
    if len(key) == 0:
        return []
    # rows of one frame are contiguous in file order; split where the key changes
    starts = np.concatenate([[0], np.where(np.diff(key) != 0)[0] + 1])
    ends = np.concatenate([starts[1:], [len(key)]])
    frames = [feat[a:b] for a, b in zip(starts, ends)]
    times = t[starts]
    # split into segments at time gaps
    cut = np.where(np.diff(times) > gap_s)[0] + 1
    bounds = np.concatenate([[0], cut, [len(frames)]])
    return [(frames[a:b], times[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]


def resample_centre(pts, n_points, rng):
    """Same per-frame convention as pg_prep.load_track: subsample (or pad by
    repetition) to n_points, then subtract the frame mean on every channel."""
    n = len(pts)
    if n >= n_points:
        idx = rng.choice(n, n_points, replace=False)
    else:
        idx = np.concatenate([np.arange(n), rng.choice(n, n_points - n, replace=True)])
    f = pts[idx]
    return f - f.mean(0, keepdims=True)


def all_csvs(root):
    return sorted(Path(root).glob("room*/*/*_route/*_radar/*.csv"))
