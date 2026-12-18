"""Run the tracker over people-gait and pack per-person tracked frames for training
and evaluation (mp_train.py / mp_eval.py, on Colab). CPU only; needs mp_prep.py output.

Three kinds of tracks:
  kind 0  single-person recordings -> TRAINING / VALIDATION data. Per frame, the
          largest confirmed track's points (= the person; drops clutter and ghosts),
          so training inputs look like what the tracker hands the model in real scenes.
          Split by time: last 15% of each recording = val (mp_composite.VAL_FRAC).
  kind 1  composite scenes from val frames (exact per-point labels), N=1..5.
          N=1 is the gate: same as plain validation through the tracker.
  kind 2  real multi-person recordings (only the set of people is known).

Every stored frame is padded to NP points (64; --np, e.g. 128 for fused radars) (random subsample if a cluster has
more, which is rare) with its true point count, uncentred, 5 channels
[x, y, z, doppler, intensity].

Writes PG_TRACKS_<tracker>.npz:
  X (F, 64, 5) float16, cnt (F,) uint8, t (F,) float64, shared (F,) bool,
  true (F,) int16 (composite: majority true id of the frame's points, else -1),
  purity (F,) float16 (composite: share of points with that id, else nan),
  trk_off (K+1,), trk_kind, trk_band, trk_label (person id: single = the person,
  composite = majority over the track, real = -1), trk_split (0 train, 1 val, 2 test),
  trk_scene, scene_kind, scene_band, scene_n, scene_route, scene_room, scene_ids
"""
import argparse, json, os, tempfile
from multiprocessing import Pool

import numpy as np

import mp_composite as C
import mp_prep
import mp_tracker as T
import paths
from data import NSTEPS

NP = 64
COMP_SCENES = 20          # composite scenes per band per N
COMP_FRAMES = 600         # 60 s each
S1 = SM = CFG = None
BANDS = ("77Ghz_radar", "60Ghz_radar")


def _init(cfg, raw_single=None, raw_multi=None, bands=None, np_points=64):
    """cfg: one tracker config for all bands, or {band: config} (mp_tracker_best.json)."""
    global S1, SM, CFG, BANDS, NP
    BANDS = tuple(bands) if bands else BANDS
    NP = int(np_points)
    assert 1 <= np_points <= 255, "cnt is stored as uint8: --np must be at most 255"
    S1 = mp_prep.load(raw_single or paths.PG_RAW_SINGLE)       # lazy: arrays are read when first used
    SM = mp_prep.load(raw_multi or paths.PG_RAW_MULTI)
    per = cfg if all(b in cfg for b in BANDS) else {b: cfg for b in BANDS}
    CFG = {b: T.TrackerConfig(**per[b]) for b in BANDS}


def _pad(p, rng):
    n = len(p)
    if n > NP:
        p = p[rng.choice(n, NP, replace=False)]; n = NP
    out = np.zeros((NP, p.shape[1]), np.float16)
    out[:n] = p
    return out, n


def _tracks_from_run(frames, times, ids, shared, labels=None):
    """Group per-frame point ids into per-track frame lists."""
    rng = np.random.default_rng(0)
    tr = {}
    for k, (f, o) in enumerate(zip(frames, ids)):
        for tid in set(o.tolist()) - {-1}:
            m = o == tid
            x, n = _pad(f[m], rng)
            tru, pur = -1, np.nan
            if labels is not None:
                v, c = np.unique(labels[k][m], return_counts=True)
                tru, pur = int(v[np.argmax(c)]), c.max() / c.sum()
            tr.setdefault(tid, []).append((x, n, times[k], bool(shared[k].get(tid, False)), tru, pur))
    return [v for v in tr.values() if len(v) >= NSTEPS]


def job_single(r):
    """Dominant confirmed track per frame of single-person recording r -> train/val."""
    tr_idx, va_idx = C.split_frames(S1, r)
    fseg = C.frame_seg(S1)
    out = []
    for split, idx in ((0, tr_idx), (1, va_idx)):
        # run per segment piece so time gaps restart the tracker
        for s in np.unique(fseg[idx]):
            ii = idx[fseg[idx] == s]
            frames = [C.frame_points(S1, i) for i in ii]
            ids, _, shared = T.run(frames, S1["frame_t"][ii], CFG[S1["rec_device"][r]])
            rng = np.random.default_rng(int(r))
            seq = []
            for k, (f, o) in enumerate(zip(frames, ids)):
                tids, cnt = np.unique(o[o >= 0], return_counts=True)
                if len(tids) == 0:
                    if len(seq) >= NSTEPS:
                        out.append((split, seq))
                    seq = []
                    continue
                m = o == tids[np.argmax(cnt)]
                x, n = _pad(f[m], rng)
                seq.append((x, n, S1["frame_t"][ii[k]], False, -1, np.nan))
            if len(seq) >= NSTEPS:
                out.append((split, seq))
    return r, out


def job_composite(args):
    band, n, k = args
    rng = np.random.default_rng(1000 * n + k + (0 if band.startswith("77") else 500))
    room = ["room1", "room2"][k % 2]
    recs = C.pick_people(S1, band, room, n, rng)
    fr, ts, lab = C.make_composite(S1, recs, COMP_FRAMES, rng, cap=C.POINT_CAP.get(band))
    ids, _, shared = T.run(fr, ts, CFG[band])
    tracks = _tracks_from_run(fr, ts, ids, shared, lab)
    people = sorted(int(S1["rec_label"][r]) for r in recs)
    return dict(kind=1, band=band, n=n, route="mixed", room=room,
                ids="_".join(f"{p:03d}" for p in people), tracks=tracks)


def job_real(j):
    """One segment of a real multi-person recording."""
    r = int(SM["seg_rec"][j]); a, b = SM["seg_off"][j], SM["seg_off"][j + 1]
    fr = [C.frame_points(SM, i) for i in range(a, b)]
    ids, _, shared = T.run(fr, SM["frame_t"][a:b], CFG[SM["rec_device"][r]])
    return r, _tracks_from_run(fr, SM["frame_t"][a:b], ids, shared)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", choices=["full", "simple"], default="full")
    ap.add_argument("--cfg", default=str(paths.RESULTS / "mp_tracker_best.json"),
                    help="tracker settings chosen by mp_tune_tracker.py")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke test: only this many recordings/segments/scenes of each kind")
    ap.add_argument("--out", default=None)
    ap.add_argument("--raw-single", default=None, help="default prepared_pg_raw_single.npz")
    ap.add_argument("--raw-multi", default=None, help="default prepared_pg_raw_multi.npz")
    ap.add_argument("--bands", default="77Ghz_radar,60Ghz_radar", help="e.g. fused (mp_fusion.py raw)")
    ap.add_argument("--np", type=int, default=64, help="points stored per person-frame (fused radars: 128)")
    ap.add_argument("--no-single", action="store_true",
                    help="skip training data (e.g. for the 'simple' tracker eval file)")
    a = ap.parse_args()
    if a.tracker == "simple":
        cfg = dict(variant="simple", eps_m=0.5, min_samples=4)
    elif a.limit and not __import__("os").path.exists(a.cfg):
        cfg = dict(variant="full")                      # smoke test before tuning
    else:
        cfg = json.load(open(a.cfg))
    lim = (lambda xs: list(xs)[:a.limit]) if a.limit else list
    if a.tracker == "simple":
        a.no_single = True
    print("tracker config:", cfg, flush=True)

    X, CNT, TT, SH, TRU, PUR = [], [], [], [], [], []
    trk_off, tk = [0], dict(kind=[], band=[], label=[], split=[], scene=[])
    sc = dict(kind=[], band=[], n=[], route=[], room=[], ids=[])

    def add_track(seq, kind, band, label, split, scene):
        for x, n, t, s, tru, pur in seq:
            C_OUT[0] = x.shape[1]
            X.append(x); CNT.append(n); TT.append(t); SH.append(s); TRU.append(tru); PUR.append(pur)
        n_frames[0] += len(seq)
        trk_off.append(n_frames[0])
        flush()
        for k, v in zip(("kind", "band", "label", "split", "scene"), (kind, band, label, split, scene)):
            tk[k].append(v)

    def add_scene(kind, band, n, route, room, ids):
        for k, v in zip(("kind", "band", "n", "route", "room", "ids"), (kind, band, n, route, room, ids)):
            sc[k].append(v)
        return len(sc["kind"]) - 1

    init = (cfg, a.raw_single, a.raw_multi, a.bands.split(","), a.np)
    C_OUT = [5]
    tmp = tempfile.mkdtemp(prefix="mp_scenes_", dir=str(paths.PROJECT))
    parts, n_frames = [], [0]

    def flush(force=False):
        # frames go to disk in parts, so RAM stays small however many frames there are
        if X and (force or len(X) >= 100_000):
            f = os.path.join(tmp, f"part{len(parts)}.npy")
            np.save(f, np.stack(X).astype(np.float16)); parts.append(f); X.clear()
    with Pool(a.workers, initializer=_init, initargs=init) as pool:
        _init(*init)
        if not a.no_single:
            for r, pieces in pool.imap(job_single, lim(range(len(S1["rec_file"])))):
                s = add_scene(0, S1["rec_device"][r], 1, S1["rec_route"][r], S1["rec_room"][r], S1["rec_ids"][r])
                for split, seq in pieces:
                    add_track(seq, 0, S1["rec_device"][r], int(S1["rec_label"][r]), split, s)
            print(f"single: {len(tk['kind'])} track pieces, {n_frames[0]} frames", flush=True)
        jobs = [(b, n, k) for b in BANDS for n in range(1, 6)
                for k in range(min(COMP_SCENES, a.limit) if a.limit else COMP_SCENES)]
        for res in pool.imap(job_composite, jobs):
            s = add_scene(1, res["band"], res["n"], res["route"], res["room"], res["ids"])
            for seq in res["tracks"]:
                v, c = np.unique([q[4] for q in seq], return_counts=True)
                add_track(seq, 1, res["band"], int(v[np.argmax(c)]), 2, s)
        print(f"+composite: {len(tk['kind'])} tracks, {n_frames[0]} frames", flush=True)
        rec_scene = {}
        for r, tracks in pool.imap(job_real, lim(range(len(SM["seg_off"]) - 1))):
            if r not in rec_scene:
                rec_scene[r] = add_scene(2, SM["rec_device"][r], int(SM["rec_n"][r]), SM["rec_route"][r],
                                         SM["rec_room"][r], SM["rec_ids"][r])
            for seq in tracks:
                add_track(seq, 2, SM["rec_device"][r], -1, 2, rec_scene[r])
        print(f"+real: {len(tk['kind'])} tracks, {n_frames[0]} frames", flush=True)

    flush(force=True)
    XX = np.lib.format.open_memmap(os.path.join(tmp, "X.npy"), "w+", np.float16, (n_frames[0], NP, C_OUT[0]))
    o = 0
    for f in parts:
        part = np.load(f); XX[o:o + len(part)] = part; o += len(part); del part; os.remove(f)
    XX.flush()
    out = __import__("pathlib").Path(a.out) if a.out else paths.PROJECT / f"prepared_pg_tracks_{a.tracker}.npz"
    np.savez_compressed(
        out, X=XX, cnt=np.array(CNT, np.uint8), t=np.array(TT),
        shared=np.array(SH), true=np.array(TRU, np.int16), purity=np.array(PUR, np.float16),
        trk_off=np.array(trk_off, np.int64), cfg=json.dumps(cfg),
        **{f"trk_{k}": np.array(v) for k, v in tk.items()},
        **{f"scene_{k}": np.array(v) for k, v in sc.items()})
    del XX
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    print(f"-> {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
