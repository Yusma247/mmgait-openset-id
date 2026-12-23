"""Does frame stacking pull other people's points into a track? (CPU, no model)

Composite scenes are the only crowds with exact labels: every frame of a composite track stores `true`, the person
owning most of its points, and `purity`, their share. In a stacked file the 6th channel dt says which frame each
point came from (0 = the frame itself, -0.1 / +0.1 s = the neighbour frames f-1 / f+1 of the same track). So the
share of a stacked frame's points that belong to frame f's person is

    sum over sources g of  n_g * s_g  /  sum n_g,   s_g = purity_g if true_g == true_f else 1 - purity_g

(the second case is an upper bound when 3+ people share the frame). Also reported: the share of the track's own
person (trk_label), and how often a neighbour frame belongs to another person (a track switch within 0.1 s).

python mp_stack_purity.py            (both radars, about 2 x 2 GB of temporary disk)
"""
import json, os, shutil, tempfile, zipfile

import numpy as np

import paths


def band_stats(path):
    tmp = tempfile.mkdtemp(dir=paths.PROJECT)
    try:
        with zipfile.ZipFile(path) as z:
            z.extract("X.npy", tmp)
        X = np.load(os.path.join(tmp, "X.npy"), mmap_mode="r")
        D = np.load(path)
        off, kind, lab, scn = D["trk_off"], D["trk_kind"], D["trk_label"], D["trk_scene"]
        cnt, true, pur = D["cnt"].astype(int), D["true"].astype(int), D["purity"].astype(np.float64)
        scene_n = D["scene_n"]
        rows = []
        for k in np.where(kind == 1)[0]:
            a, b = off[k], off[k + 1]
            dt = np.asarray(X[a:b, :, 5], np.float32)
            valid = np.arange(dt.shape[1])[None] < cnt[a:b, None]
            n0 = ((dt == 0) & valid).sum(1)
            nm = ((dt < 0) & valid).sum(1)
            npl = ((dt > 0) & valid).sum(1)
            tr, pu = true[a:b], pur[a:b]
            L = int(lab[k])
            n = len(tr)
            own_L = np.where(tr == L, pu, 1 - pu)            # share of the track's person in each original frame

            def src(shift):
                """share of frame f's person among the points taken from frame f+shift, and a switch flag"""
                g = np.clip(np.arange(n) + shift, 0, n - 1)
                same = tr[g] == tr
                return np.where(same, pu[g], 1 - pu[g]), ~same, own_L[g]

            sm, swm, Lm = src(-1)
            sp, swp, Lp = src(+1)
            tot = n0 + nm + npl
            stacked_f = (n0 * pu + nm * sm + npl * sp) / np.maximum(tot, 1)
            stacked_L = (n0 * own_L + nm * Lm + npl * Lp) / np.maximum(tot, 1)
            foreign = (nm * swm + npl * swp) / np.maximum(tot, 1)   # share of points from a neighbour owned by someone else
            ok = (n0 > 0) & np.isfinite(pu)
            rows.append(np.stack([np.full(n, scene_n[scn[k]]), pu, stacked_f, own_L, stacked_L, foreign,
                                  ((nm > 0) & swm) | ((npl > 0) & swp), n0, tot], 1)[ok])
        return np.concatenate(rows)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    res = {}
    for band in ("77Ghz_radar", "60Ghz_radar"):
        R = band_stats(paths.PROJECT / f"prepared_pg_tracks_stack1_{band}.npz")
        print(f"\n=== {band}: composite tracks, {len(R)} frames")
        print(f"{'N':>3s} {'frames':>8s} | {'purity':>7s} {'stacked':>8s} | {'own-person':>10s} {'stacked':>8s} | "
              f"{'from switch':>11s} {'frames w/ switch':>16s} | {'points':>6s} {'stacked':>8s}")
        res[band] = {}
        for nn in sorted(set(R[:, 0].astype(int))) + ["all"]:
            r = R if nn == "all" else R[R[:, 0] == nn]
            m = r.mean(0)
            res[band][str(nn)] = dict(frames=len(r), purity=m[1], purity_stacked=m[2], track_person=m[3],
                                      track_person_stacked=m[4], points_from_switch=m[5], frames_with_switch=m[6],
                                      points=m[7], points_stacked=m[8])
            print(f"{str(nn):>3s} {len(r):8d} | {m[1]:7.3f} {m[2]:8.3f} | {m[3]:10.3f} {m[4]:8.3f} | "
                  f"{m[5]:11.3f} {m[6]:16.3f} | {m[7]:6.1f} {m[8]:8.1f}", flush=True)
    out = paths.RESULTS / "mp_stack_purity.json"
    json.dump(res, open(out, "w"), indent=1, default=float)
    print("->", out)


if __name__ == "__main__":
    main()
