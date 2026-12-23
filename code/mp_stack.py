"""Frame stacking: give every person-frame the points of its neighbouring frames (CPU data build, no training).

Measured on this data (mp_cpu_tests.py): accuracy rises from 0.22 at 8-14 points per frame to 0.67 at 30+, so
points per frame is the main limit. Following FUSE (An & Ogras, DAC 2022: merging 3 neighbouring radar frames cut
pose error 34%, 5 frames was worse) and DoppDrive (Haitman & Bialer, ICCV 2025: Doppler-gated temporal
aggregation), each frame f of a track gets the points of frames f-K..f+K of the SAME track:
  * motion compensation: a neighbour frame is shifted so its point centroid (x, y) sits on frame f's centroid,
    which removes the whole-body walking motion (about 12 cm per frame) and keeps limb motion
  * Doppler gate: a neighbour point is kept only if |its Doppler - its frame's mean Doppler| * |dt| <= GATE m,
    i.e. limb points that move fast relative to the body (and would smear) are dropped
  * a 6th channel dt = t_neighbour - t_f (0 for the frame's own points) so the network can tell them apart
  * at most NP points: all own points first, then neighbours, nearest in time first
Neighbours only come from the same track and within |d| * 0.15 s, so nothing crosses a gap or another person.

Writes one band per file (the full two-band file at 128 points would not fit in 8 GB RAM):
prepared_pg_tracks_stack<K>_<band>.npz with the same keys as prepared_pg_tracks_*.npz, X (F, NP, 6) float16.

python mp_stack.py --band 77Ghz_radar --k 1 --np 128
"""
import argparse, os, shutil, tempfile, zipfile

import numpy as np

import paths

FRAME_DT = 0.1


def stack_track(X, cnt, t, K, NP, gate, rng):
    """X (n, P, 5) points of one track, cnt (n,), t (n,) -> (n, NP, 6) float32, new counts, kept-share stats"""
    n = len(cnt)
    pts = [X[i, :cnt[i]].astype(np.float32) for i in range(n)]
    cen = np.array([p[:, :2].mean(0) if len(p) else [np.nan, np.nan] for p in pts])
    mdop = np.array([p[:, 3].mean() if len(p) else 0.0 for p in pts])
    out = np.zeros((n, NP, 6), np.float32)
    new_cnt = np.zeros(n, np.int64)
    offered = kept = 0
    for f in range(n):
        own = pts[f]
        parts = [np.concatenate([own, np.zeros((len(own), 1), np.float32)], 1)]
        if len(own):
            for d in sorted(range(-K, K + 1), key=abs):
                g = f + d
                if d == 0 or g < 0 or g >= n or not len(pts[g]) or abs(t[g] - t[f]) > abs(d) * FRAME_DT * 1.5:
                    continue
                dt = float(t[g] - t[f])
                q = pts[g]
                ok = np.abs(q[:, 3] - mdop[g]) * abs(dt) <= gate
                offered += len(q); kept += int(ok.sum())
                q = q[ok].copy()
                if not len(q):
                    continue
                q[:, :2] += cen[f] - cen[g]
                q = q[rng.permutation(len(q))]
                parts.append(np.concatenate([q, np.full((len(q), 1), dt, np.float32)], 1))
        allp = np.concatenate(parts)[:NP]
        out[f, :len(allp)] = allp
        new_cnt[f] = len(allp)
    return out, new_cnt, offered, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", required=True, choices=["77Ghz_radar", "60Ghz_radar"])
    ap.add_argument("--k", type=int, default=1, help="neighbour frames on each side (FUSE: 1 best, 2 worse)")
    ap.add_argument("--np", type=int, default=128)
    ap.add_argument("--gate", type=float, default=0.08, help="metres of allowed limb smear (Doppler gate)")
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--limit", type=int, default=0, help="first N tracks only (timing test)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    assert a.np <= 255, "cnt is uint8"
    tmp = tempfile.mkdtemp(dir=paths.PROJECT)
    try:
        with zipfile.ZipFile(a.tracks) as z:                 # X to disk once, then memory-map it (RAM)
            z.extract("X.npy", tmp)
        X = np.load(os.path.join(tmp, "X.npy"), mmap_mode="r")
        D = np.load(a.tracks)
        off = D["trk_off"]
        keep = np.where(D["trk_band"] == a.band)[0]
        if a.limit:
            keep = keep[:a.limit]
        lens = off[keep + 1] - off[keep]
        new_off = np.concatenate([[0], np.cumsum(lens)])
        F = int(new_off[-1])
        print(f"{a.band}: {len(keep)} tracks, {F} frames; K={a.k}, NP={a.np}, gate {a.gate} m", flush=True)
        XX = np.lib.format.open_memmap(os.path.join(tmp, "XS.npy"), "w+", np.float16, (F, a.np, 6))
        cnt_in, t_all = D["cnt"], D["t"]
        CNT = np.zeros(F, np.uint8)
        frame_idx = np.concatenate([np.arange(off[k], off[k + 1]) for k in keep])
        rng = np.random.default_rng(0)
        offered = kept = 0
        for i, k in enumerate(keep):
            a0, b0 = off[k], off[k + 1]
            xs, cs, o, kp = stack_track(np.asarray(X[a0:b0]), cnt_in[a0:b0], t_all[a0:b0], a.k, a.np, a.gate, rng)
            XX[new_off[i]:new_off[i + 1]] = xs; CNT[new_off[i]:new_off[i + 1]] = cs
            offered += o; kept += kp
            if i % 2000 == 0:
                print(f"  track {i}/{len(keep)}", flush=True)
        XX.flush()
        before, after = cnt_in[frame_idx].astype(float), CNT.astype(float)
        print(f"points per frame: median {np.median(before):.0f} -> {np.median(after):.0f}, "
              f"mean {before.mean():.1f} -> {after.mean():.1f}; at the {a.np} cap {(CNT >= a.np).mean():.3f}; "
              f"neighbour points kept by the Doppler gate {kept / max(offered, 1):.2f}", flush=True)
        for kind in (0, 1, 2):
            fr = np.concatenate([np.arange(new_off[i], new_off[i + 1]) for i in np.where(D["trk_kind"][keep] == kind)[0]] or [[]]).astype(int)
            if len(fr):
                print(f"  kind {kind}: median {np.median(before[fr]):.0f} -> {np.median(after[fr]):.0f}")
        out = a.out or str(paths.PROJECT / f"prepared_pg_tracks_stack{a.k}_{a.band}.npz")
        per_track = {k: D[k][keep] for k in D.files if k.startswith("trk_") and k != "trk_off"}
        np.savez_compressed(
            out, X=XX, cnt=CNT, t=t_all[frame_idx], shared=D["shared"][frame_idx], true=D["true"][frame_idx],
            purity=D["purity"][frame_idx], trk_off=new_off.astype(np.int64),
            **per_track, **{k: D[k] for k in D.files if k.startswith("scene_") or k == "cfg"},
            stack=np.array([a.k, a.np, a.gate]))
        del XX, X
        print(f"-> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
