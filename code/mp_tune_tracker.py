"""Tune the tracker locally (CPU) on three kinds of data, per band:
  single  - real single-person chunks: exactly 1 confirmed track should exist
  comp    - composite scenes (exact labels, N=2..5): purity / coverage / swaps / count
  real    - real multi-person chunks (N=2..5): confirmed-track count should equal N
Writes results/mp_tracker_tuning.json and prints a table.
"""
import argparse, itertools, json
from multiprocessing import Pool

import numpy as np

import mp_composite as C
import mp_prep
import mp_tracker as T
import paths

CHUNK = 300          # frames (30 s) per evaluated chunk
BANDS = ["77Ghz_radar", "60Ghz_radar"]
S1 = SM = None


def chunks_real(S, n, band, k, rng):
    """k chunks of CHUNK consecutive frames from real recordings with n people."""
    segs = [j for j in range(len(S["seg_off"]) - 1)
            if S["rec_n"][S["seg_rec"][j]] == n and S["rec_device"][S["seg_rec"][j]] == band
            and S["seg_off"][j + 1] - S["seg_off"][j] >= CHUNK]
    out = []
    for j in rng.choice(segs, min(k, len(segs)), replace=False):
        a = rng.integers(S["seg_off"][j], S["seg_off"][j + 1] - CHUNK + 1)
        out.append(([C.frame_points(S, i) for i in range(a, a + CHUNK)], S["frame_t"][a:a + CHUNK]))
    return out


def swap_rate(pred, true):
    hist, swaps, tot = {}, 0, 0
    for p_f, t_f in zip(pred, true):
        for p in set(p_f.tolist()) - {-1}:
            vals, cnt = np.unique(t_f[p_f == p], return_counts=True)
            t = int(vals[np.argmax(cnt)])
            h = hist.setdefault(p, {})
            if h and t != max(h, key=h.get):
                swaps += 1
            h[t] = h.get(t, 0) + 1
            tot += 1
    return swaps / max(tot, 1)


def evaluate(cfg_dict, seed=0):
    cfg = T.TrackerConfig(**cfg_dict)
    rng = np.random.default_rng(seed)
    res = {}
    for band in BANDS:
        r = {}
        # single person: count == 1
        ch = chunks_real(S1, 1, band, 12, rng)
        cnt = np.concatenate([T.run(f, t, cfg)[1] for f, t in ch])
        r["single_count1"] = float((cnt == 1).mean())
        r["single_count0"] = float((cnt == 0).mean())
        # composites
        for n in (2, 3, 5):
            pur, cov, cacc, sw = [], [], [], []
            for k in range(6):
                room = ["room1", "room2"][k % 2]
                recs = C.pick_people(S1, band, room, n, rng)
                fr, ts, lab = C.make_composite(S1, recs, CHUNK, rng, cap=C.POINT_CAP[band])
                ids, nc, _ = T.run(fr, ts, cfg)
                P, L = np.concatenate(ids), np.concatenate(lab)
                a = P >= 0
                correct = 0
                for p in np.unique(P[a]):
                    _, cnt = np.unique(L[P == p], return_counts=True)
                    correct += cnt.max()
                pur.append(correct / max(a.sum(), 1)); cov.append(a.mean())
                cacc.append((nc == n).mean()); sw.append(swap_rate(ids, lab))
            r[f"comp{n}_purity"] = float(np.mean(pur)); r[f"comp{n}_coverage"] = float(np.mean(cov))
            r[f"comp{n}_count"] = float(np.mean(cacc)); r[f"comp{n}_swap"] = float(np.mean(sw))
        # real multi-person: count == n
        for n in (2, 3, 4, 5):
            ch = chunks_real(SM, n, band, 8, rng)
            cnt = np.concatenate([T.run(f, t, cfg)[1] for f, t in ch])
            r[f"real{n}_count"] = float((cnt == n).mean())
            r[f"real{n}_under"] = float((cnt < n).mean())
        res[band] = r
    return cfg_dict, res


def _init():
    global S1, SM
    S1 = mp_prep.load(paths.PG_RAW_SINGLE)
    SM = mp_prep.load(paths.PG_RAW_MULTI)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    grid = [dict(variant="simple", eps_m=0.5, min_samples=4)]
    grid += [dict(variant="full", eps_m=e, min_samples=m, confirm_m=cm, birth_min_pts=b)
             for e, m, cm, b in itertools.product([0.4, 0.6], [4, 8], [5, 8], [0, 10])]
    with Pool(a.workers, initializer=_init) as p:
        out = p.map(evaluate, grid)
    json.dump([dict(cfg=c, res=r) for c, r in out],
              open(paths.RESULTS / "mp_tracker_tuning.json", "w"), indent=1)
    keys = ["single_count1", "comp2_purity", "comp3_purity", "comp5_purity", "comp3_swap",
            "comp3_count", "real2_count", "real3_count", "real4_count", "real5_count", "real5_under"]
    for band in BANDS:
        print(f"\n== {band}")
        print(f"{'variant':7s} {'eps':>4s} {'ms':>3s} {'cm':>3s} {'bp':>3s} " + " ".join(f"{k[:13]:>13s}" for k in keys))
        for c, r in out:
            print(f"{c['variant']:7s} {c['eps_m']:4.1f} {c['min_samples']:3d} {c.get('confirm_m', 5):3d} {c.get('birth_min_pts', 0):3d} "
                  + " ".join(f"{r[band][k]:13.3f}" for k in keys))


if __name__ == "__main__":
    main()
