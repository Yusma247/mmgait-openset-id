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


def chunks_real(S, n, band, k, rng, split=None):
    """k chunks of CHUNK consecutive frames from real recordings with n people."""
    segs = [j for j in range(len(S["seg_off"]) - 1)
            if S["rec_n"][S["seg_rec"][j]] == n and S["rec_device"][S["seg_rec"][j]] == band
            and S["seg_off"][j + 1] - S["seg_off"][j] >= CHUNK
            and (split is None or int(S["seg_rec"][j]) % 2 == split)]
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


def evaluate(cfg_dict, seed=0, split=None):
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
            ch = chunks_real(SM, n, band, 8, rng, split)
            cnt = np.concatenate([T.run(f, t, cfg)[1] for f, t in ch])
            r[f"real{n}_count"] = float((cnt == n).mean())
            r[f"real{n}_under"] = float((cnt < n).mean())
        res[band] = r
    return cfg_dict, res


def evaluate_split(job):
    cfg_dict, split = job
    return evaluate(cfg_dict, 0, split)


def _init():
    global S1, SM
    S1 = mp_prep.load(paths.PG_RAW_SINGLE)
    SM = mp_prep.load(paths.PG_RAW_MULTI)


def score(r):
    """one number per config: real-count hits (what the tracker is tuned on) + composite purity - swaps."""
    v = []
    for band in BANDS:
        b = r[band]
        v.append(np.mean([b[f"real{n}_count"] for n in (2, 3, 4, 5)]) + b["single_count1"]
                 + np.mean([b[f"comp{n}_purity"] for n in (2, 3, 5)]) - np.mean([b[f"comp{n}_swap"] for n in (2, 3, 5)]))
    return float(np.mean(v))


def report_split(grid, res):
    half = {0: [], 1: []}
    for i, (cfg, r) in enumerate(res):
        half[i % 2].append((cfg, r, score(r)))
    print("score = real count hits + single count + comp purity - comp swaps (mean over bands)")
    print(f"{'config':58s} {'even half':>10s} {'odd half':>10s}")
    for (c0, r0, s0), (c1, r1, s1) in zip(half[0], half[1]):
        print(f"{json.dumps(c0)[:56]:58s} {s0:10.3f} {s1:10.3f}")
    b0 = max(range(len(grid)), key=lambda i: half[0][i][2]); b1 = max(range(len(grid)), key=lambda i: half[1][i][2])
    print(f"\nbest on even half: #{b0}  -> on the odd half it scores {half[1][b0][2]:.3f} (odd-half best {half[1][b1][2]:.3f})")
    print(f"best on odd half:  #{b1}  -> on the even half it scores {half[0][b1][2]:.3f} (even-half best {half[0][b0][2]:.3f})")
    json.dump([dict(cfg=c, even=r0, odd=r1) for (c, r0, _), (_, r1, _) in zip(half[0], half[1])],
              open(paths.RESULTS / "mp_tracker_split.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--split", action="store_true",
                    help="honest check: score every config on two disjoint halves of the real recordings "
                         "(even / odd recording index); pick on one half, report on the other")
    a = ap.parse_args()
    grid = [dict(variant="simple", eps_m=0.5, min_samples=4)]
    grid += [dict(variant="full", eps_m=e, min_samples=m, confirm_m=cm, birth_min_pts=b)
             for e, m, cm, b in itertools.product([0.4, 0.6], [4, 8], [5, 8], [0, 10])]
    if a.split:
        jobs = [(g, sp) for g in grid for sp in (0, 1)]
        with Pool(a.workers, initializer=_init) as p:
            res = p.map(evaluate_split, jobs)
        report_split(grid, res)
        return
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
