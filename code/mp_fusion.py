"""Fuse the 60 GHz and 77 GHz radars of people-gait into one point cloud (CPU).

The two radars record at the same time on a common clock (measured offset 0.0 s) but stand at
opposite ends of the room (about 7.5 m apart, rotated about 174 deg). A rigid 2-D transform per
room, fitted on the single-person walks seen by both radars, maps 60 GHz points into the
77 GHz frame. Each 77 GHz frame then gets the points of the nearest 60 GHz frame (|dt| <= 50 ms).
Fused points carry a 6th channel: 0 = 77 GHz, 1 = 60 GHz (Doppler is radial to each radar, so
its sign means different things for the two sources).

  python mp_fusion.py calib        fit and save results/mp_fusion_calib.json
  python mp_fusion.py count        does fusion help the tracker count people? (real scenes)
  python mp_fusion.py raw          write prepared_pg_raw_{single,multi}_fused.npz (same layout as mp_prep.py,
                                   device "fused", 6 channels) for mp_scenes.py --bands fused
"""
import functools
import argparse, json

import numpy as np

import mp_prep
import mp_tracker as TR
import paths

CALIB = paths.RESULTS / "mp_fusion_calib.json"
MAX_DT = 0.05


def frames_of(S, r):
    so = S["seg_off"]
    segs = np.where(S["seg_rec"] == r)[0]
    return [np.arange(so[j], so[j + 1]) for j in segs]


def centroid_track(S, r):
    fr = np.concatenate(frames_of(S, r))
    fo, P = S["frame_off"], S["P"]
    c = np.array([np.median(P[fo[i]:fo[i + 1], :3].astype(np.float32), 0) if fo[i + 1] > fo[i]
                  else [np.nan] * 3 for i in fr])
    return S["frame_t"][fr], c


def nearest(t_src, t_dst):
    """index into t_dst nearest to each t_src, and whether it is within MAX_DT."""
    j = np.clip(np.searchsorted(t_dst, t_src), 1, len(t_dst) - 1)
    j = np.where(np.abs(t_dst[j - 1] - t_src) < np.abs(t_dst[j] - t_src), j - 1, j)
    return j, np.abs(t_dst[j] - t_src) <= MAX_DT


def pairs(S):
    key = {}
    for r in range(len(S["rec_file"])):
        key.setdefault((S["rec_room"][r], S["rec_route"][r], int(S["rec_n"][r]), S["rec_ids"][r]), {})[
            S["rec_device"][r]] = r
    return {k: (d["77Ghz_radar"], d["60Ghz_radar"]) for k, d in key.items() if len(d) == 2}


def kabsch(a, b):
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, d]) @ U.T
    return R, mb - R @ ma


def calibrate():
    S = mp_prep.load(paths.PG_RAW_SINGLE)
    by_room = {}
    for (room, route, n, ids), (r7, r6) in pairs(S).items():
        t7, c7 = centroid_track(S, r7)
        t6, c6 = centroid_track(S, r6)
        j, ok = nearest(t6, t7)
        ok &= np.isfinite(c6[:, 0]) & np.isfinite(c7[j, 0])
        by_room.setdefault(room, []).append((c6[ok], c7[j[ok]]))
    out = {}
    for room, L in by_room.items():
        a = np.concatenate([x[0] for x in L]); b = np.concatenate([x[1] for x in L])
        R, t = kabsch(a[:, :2], b[:, :2])
        dz = float(np.median(b[:, 2] - a[:, 2]))
        res = np.linalg.norm(a[:, :2] @ R.T + t - b[:, :2], axis=1)
        out[room] = dict(R=R.tolist(), t=t.tolist(), dz=dz, walks=len(L),
                         resid_median_m=float(np.median(res)), resid_p90_m=float(np.percentile(res, 90)),
                         rot_deg=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
        print(f"{room}: {len(L)} walks, rotation {out[room]['rot_deg']:+.1f} deg, shift {t[0]:+.2f},{t[1]:+.2f} m, "
              f"dz {dz:+.2f} m, residual median {out[room]['resid_median_m']:.2f} m (p90 {out[room]['resid_p90_m']:.2f})")
    json.dump(out, open(CALIB, "w"), indent=1)
    print("->", CALIB)
    return out


def fused_frames(S, r7, r6, calib):
    """list of (frames, times) per 77 GHz segment; frames are (n, 6) arrays."""
    c = calib[S["rec_room"][r7]]
    R, t, dz = np.array(c["R"]), np.array(c["t"]), c["dz"]
    fo, P, ft = S["frame_off"], S["P"], S["frame_t"]
    f6 = np.concatenate(frames_of(S, r6))
    out = []
    for fr in frames_of(S, r7):
        j, ok = nearest(ft[fr], ft[f6])
        frames = []
        for i, jj, o in zip(fr, j, ok):
            a = P[fo[i]:fo[i + 1]].astype(np.float32)
            a = np.c_[a, np.zeros(len(a), np.float32)]
            if o:
                k = f6[jj]
                b = P[fo[k]:fo[k + 1]].astype(np.float32).copy()
                b[:, :2] = b[:, :2] @ R.T + t
                b[:, 2] += dz
                a = np.r_[a, np.c_[b, np.ones(len(b), np.float32)]]
            frames.append(a)
        out.append((frames, ft[fr]))
    return out


@functools.lru_cache(None)
def _count_cfgs():
    best = json.load(open(paths.RESULTS / "mp_tracker_best.json"))
    return {"77 GHz alone": ("77", best["77Ghz_radar"]), "60 GHz alone": ("60", best["60Ghz_radar"]),
            "fused, 60 GHz settings": ("fused", best["60Ghz_radar"]),
            "fused, denser settings": ("fused", dict(best["60Ghz_radar"], min_samples=12, birth_min_pts=15))}


def _count_rec(args):
    """One multi-person recording pair: draw chunks, run every tracker config. Own RNG per recording so the
    result does not depend on worker scheduling."""
    n, r7, r6, chunks_per_rec, chunk, seed = args
    rng = np.random.default_rng([seed, int(r7)])
    segs = [s for s in fused_frames(_S, r7, r6, _CAL) if len(s[0]) >= chunk]
    pts = {"77": [], "60": [], "fused": []}
    res = {k: [] for k in _count_cfgs()}
    for _ in range(chunks_per_rec if segs else 0):
        frames, times = segs[rng.integers(len(segs))]
        a = rng.integers(0, len(frames) - chunk + 1)
        F, Tm = frames[a:a + chunk], times[a:a + chunk]
        src = {"fused": F, "77": [f[f[:, 5] == 0] for f in F], "60": [f[f[:, 5] == 1] for f in F]}
        for k in pts:
            pts[k].append(np.mean([len(f) for f in src[k]]) / n)
        for name, (which, cfg) in _count_cfgs().items():
            _, cnt, _ = TR.run(src[which], Tm, TR.TrackerConfig(**cfg))
            res[name].append((float((cnt == n).mean()), float((cnt > n).mean()), float((cnt < n).mean())))
    return n, pts, res


def count_test(chunks_per_rec=3, chunk=300, seed=0, workers=3):
    from multiprocessing import Pool
    SM = mp_prep.load(paths.PG_RAW_MULTI)
    jobs = [(n, r7, r6, chunks_per_rec, chunk, seed) for (room, route, n, ids), (r7, r6) in pairs(SM).items()]
    del SM
    res = {k: {} for k in _count_cfgs()}
    pts = {"77": [], "60": [], "fused": []}
    with Pool(workers, initializer=_init_raw, initargs=(paths.PG_RAW_MULTI,)) as pool:
        for n, p, r in pool.imap_unordered(_count_rec, jobs):
            for k in pts:
                pts[k] += p[k]
            for name, v in r.items():
                res[name].setdefault(n, []).extend(v)
    print("points per person per frame (all points in the frame / N): "
          + ", ".join(f"{k} {np.median(v):.0f}" for k, v in pts.items()))
    print("share of frames with exactly N / MORE than N / FEWER than N confirmed tracks "
          "(real multi-person recordings, both radars present; 'more' = ghost or split tracks)")
    print(f"{'':26s}" + "".join(f"{'N=' + str(n):>17s}" for n in (2, 3, 4, 5)))
    out = {}
    for name, d in res.items():
        m = {n: np.mean(d[n], 0) for n in (2, 3, 4, 5)}
        out[name] = {str(n): dict(exact=float(v[0]), over=float(v[1]), under=float(v[2])) for n, v in m.items()}
        print(f"{name:26s}" + "".join(f"{v[0]:7.2f}/{v[1]:.2f}/{v[2]:.2f}" for v in m.values()))
    json.dump(dict(points_per_person=dict((k, float(np.median(v))) for k, v in pts.items()), count=out),
              open(paths.RESULTS / "mp_fusion_count.json", "w"), indent=1)


_S = _CAL = None


def _init_raw(path):
    global _S, _CAL
    _S = mp_prep.load(path); _CAL = json.load(open(CALIB))


def _fuse_pair(args):
    key, r7, r6 = args
    return key, r7, fused_frames(_S, r7, r6, _CAL)


def build_raw(src, out, workers=4):
    from multiprocessing import Pool
    S = mp_prep.load(src)
    jobs = [(k, r7, r6) for k, (r7, r6) in pairs(S).items()]
    P, foff, ft, soff, srec = [], [0], [], [0], []
    rec = dict(file=[], room=[], n=[], route=[], device=[], ids=[], label=[])
    npts = nfr = 0
    with Pool(workers, initializer=_init_raw, initargs=(src,)) as pool:
        for r, (key, r7, segs) in enumerate(pool.imap(_fuse_pair, jobs)):
            rec["file"].append(str(S["rec_file"][r7]).replace("77Ghz_radar", "fused"))
            for k in ("room", "n", "route", "ids", "label"):
                rec[k].append(S["rec_" + k][r7])
            rec["device"].append("fused")
            for frames, times in segs:
                for f in frames:
                    P.append(f); npts += len(f); foff.append(npts)
                ft.append(times); nfr += len(frames)
                soff.append(nfr); srec.append(r)
    np.savez_compressed(out, P=np.concatenate(P).astype(np.float16), frame_off=np.array(foff, np.int64),
                        frame_t=np.concatenate(ft), seg_off=np.array(soff, np.int64),
                        seg_rec=np.array(srec, np.int64), **{f"rec_{k}": np.array(v) for k, v in rec.items()})
    print(f"{out}: {len(jobs)} recordings, {len(srec)} segments, {nfr} frames, {npts} points", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["calib", "count", "raw"])
    a = ap.parse_args()
    if a.what == "calib":
        calibrate()
    elif a.what == "count":
        count_test()
    else:
        build_raw(paths.PG_RAW_SINGLE, paths.PROJECT / "prepared_pg_raw_single_fused.npz")
        build_raw(paths.PG_RAW_MULTI, paths.PROJECT / "prepared_pg_raw_multi_fused.npz")
