"""Pack the raw people-gait recordings into compact npz files for the multi-person
pipeline (mp_*.py). Frames are kept UNCENTRED and at their real point count (no
resampling), so that the tracker can use positions and mp_data.py can apply sparsity
augmentation before resampling to 64 points.

Writes (project root):
  prepared_pg_raw_single.npz   all N=1 recordings (training / validation / composites)
  prepared_pg_raw_multi.npz    all N>1 recordings (real multi-person test scenes)

Layout of each file:
  P          (n_points, 5) float16   x, y, z, doppler, intensity
  frame_off  (n_frames+1,) int64     frame i = P[frame_off[i]:frame_off[i+1]]
  frame_t    (n_frames,)  float64    seconds
  seg_off    (n_segs+1,)  int64      segment j = frames seg_off[j]:seg_off[j+1]
  seg_rec    (n_segs,)    int64      recording index
  rec_*      per recording: file, room, n, route, device, ids ("006_011_098"),
             label (single-person id, -1 for multi)
Segments shorter than MIN_SEG_FRAMES are dropped (cannot hold one 3 s window).
"""
import argparse
from multiprocessing import Pool

import numpy as np

import mp_raw
import paths
from data import NSTEPS

MIN_SEG_FRAMES = NSTEPS


def _load(path):
    meta = mp_raw.parse_name(path)
    segs = [s for s in mp_raw.read_frames(path) if len(s[0]) >= MIN_SEG_FRAMES]
    return str(path.relative_to(paths.PEOPLE_GAIT)), meta, segs


def pack(results, out):
    P, foff, ft, soff, srec = [], [0], [], [0], []
    rec = dict(file=[], room=[], n=[], route=[], device=[], ids=[], label=[])
    npts = nfr = 0
    for r, (rel, meta, segs) in enumerate(results):
        rec["file"].append(rel)
        for k in ("room", "n", "route", "device"):
            rec[k].append(meta[k])
        rec["ids"].append(meta["stem"])
        rec["label"].append(meta["ids"][0] if meta["n"] == 1 else -1)
        for frames, times in segs:
            for f in frames:
                P.append(f); npts += len(f); foff.append(npts)
            ft.append(times); nfr += len(frames)
            soff.append(nfr); srec.append(r)
    np.savez_compressed(
        out, P=np.concatenate(P).astype(np.float16), frame_off=np.array(foff, np.int64),
        frame_t=np.concatenate(ft), seg_off=np.array(soff, np.int64),
        seg_rec=np.array(srec, np.int64),
        **{f"rec_{k}": np.array(v) for k, v in rec.items()})
    print(f"{out}: {len(results)} recordings, {len(srec)} segments, {nfr} frames, {npts} points")


class _Lazy(dict):
    """dict of npz arrays, each read from disk the first time it is used (saves RAM in worker pools)."""
    def __init__(self, path):
        super().__init__(); self._f = np.load(path, allow_pickle=False)

    def __missing__(self, k):
        v = self._f[k]; self[k] = v; return v

    def keys(self):
        return self._f.files

    def __contains__(self, k):
        return k in self._f.files

    def __iter__(self):
        return iter(self._f.files)

    def __len__(self):
        return len(self._f.files)

    def get(self, k, default=None):
        return self[k] if k in self else default

    def items(self):                                  # loads every array
        return [(k, self[k]) for k in self._f.files]

    def values(self):
        return [self[k] for k in self._f.files]


def load(path):
    return _Lazy(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    files = mp_raw.all_csvs(paths.require(paths.PEOPLE_GAIT, "people-gait-master"))
    with Pool(a.workers) as p:
        res = p.map(_load, files, chunksize=4)
    single = [r for r in res if r[1]["n"] == 1]
    multi = [r for r in res if r[1]["n"] > 1]
    pack(single, paths.PG_RAW_SINGLE)
    pack(multi, paths.PG_RAW_MULTI)


if __name__ == "__main__":
    main()
