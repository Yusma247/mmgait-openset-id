"""Random-finite-set people counter: a Gaussian-mixture PHD filter (Vo & Ma 2006) on cluster
measurements, with extended-target style cluster splitting (a cluster much wider than one person
is split by k-means into k sub-measurements, the partitioning idea of Granstrom et al.).
Compared with the current tracker (mp_tracker.py) on how often the number of people is right.

  python mp_phd.py            count test on real multi-person chunks, both radars (CPU)
"""
import json
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
from sklearn.cluster import DBSCAN, KMeans

import mp_composite as C
import mp_prep
import mp_tracker as TR
import mp_tune_tracker as TT
import paths


@dataclass
class PHDConfig:
    eps_m: float = 0.4
    min_samples: int = 4
    birth_min_pts: int = 0
    width_one: float = 0.35     # principal std (m) above which a cluster holds >= 2 people
    width_step: float = 0.25    # each further step adds a person
    max_split: int = 3
    p_s: float = 0.98
    p_d: float = 0.8
    clutter: float = 0.5        # expected ghost measurements per frame
    area: float = 100.0         # m^2 over which ghosts are spread
    w_birth: float = 0.05
    q_acc: float = 2.0
    r_m: float = 0.15
    prune: float = 1e-4
    merge_maha: float = 4.0
    max_comp: int = 60
    w_extract: float = 0.5


def measurements(pts, c):
    if len(pts) < c.min_samples:
        return np.zeros((0, 2))
    lab = DBSCAN(eps=c.eps_m, min_samples=c.min_samples).fit_predict(pts[:, :2])
    Z = []
    for k in set(lab.tolist()) - {-1}:
        p = pts[lab == k, :2]
        if len(p) < c.birth_min_pts:
            continue
        s1 = np.sqrt(np.linalg.eigvalsh(np.cov(p.T))[-1]) if len(p) > 2 else 0.0
        m = 1 if s1 <= c.width_one else min(c.max_split, 2 + int((s1 - c.width_one) // c.width_step))
        if m > 1 and len(p) >= 2 * m:
            km = KMeans(m, n_init=3, random_state=0).fit(p)
            Z.extend(km.cluster_centers_)
        else:
            Z.append(p.mean(0))
    return np.array(Z).reshape(-1, 2)


def run(frames, times, c=None):
    c = c or PHDConfig()
    H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
    R = np.eye(2) * c.r_m ** 2
    kappa = c.clutter / c.area
    w, m, P = np.zeros(0), np.zeros((0, 4)), np.zeros((0, 4, 4))
    births = np.zeros((0, 2))
    counts = []
    t_prev = None
    for pts, t in zip(frames, times):
        dt = 0.1 if t_prev is None else max(1e-3, min(t - t_prev, 1.0)); t_prev = t
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * c.q_acc ** 2
        # predict survivors, add births at last frame's unexplained measurements
        w = w * c.p_s
        m = m @ F.T
        P = F @ P @ F.T + Q
        if len(births):
            w = np.r_[w, np.full(len(births), c.w_birth)]
            m = np.r_[m, np.c_[births, np.zeros((len(births), 2))]]
            P = np.r_[P, np.repeat(np.diag([c.r_m ** 2, c.r_m ** 2, 1.0, 1.0])[None], len(births), 0)]
        Z = measurements(pts, c)
        # update
        if len(w):
            S = H @ P @ H.T + R                        # (J,2,2)
            Sinv = np.linalg.inv(S)
            K = P @ H.T @ Sinv                         # (J,4,2)
            Pu = (np.eye(4)[None] - K @ H) @ P
            mz = m @ H.T                               # (J,2)
            det = np.linalg.det(S)
        new_w, new_m, new_P = [w * (1 - c.p_d)], [m], [P]
        explained = np.zeros(len(Z))
        for i, z in enumerate(Z):
            if not len(w):
                break
            d = z - mz
            q = np.exp(-0.5 * np.einsum("ji,jik,jk->j", d, Sinv, d)) / (2 * np.pi * np.sqrt(det))
            num = c.p_d * w * q
            wz = num / (kappa + num.sum())
            explained[i] = wz.sum()
            new_w.append(wz); new_m.append(m + np.einsum("jik,jk->ji", K, d)); new_P.append(Pu)
        w, m, P = np.concatenate(new_w), np.concatenate(new_m), np.concatenate(new_P)
        births = Z[explained < 0.5]
        # prune and merge
        keep = w > c.prune
        w, m, P = w[keep], m[keep], P[keep]
        order = np.argsort(-w)
        w, m, P = w[order], m[order], P[order]
        Wn, Mn, Pn = [], [], []
        used = np.zeros(len(w), bool)
        for j in range(len(w)):
            if used[j]:
                continue
            Pi = np.linalg.inv(P[j][:2, :2])
            dd = m[:, :2] - m[j, :2]
            close = (~used) & (np.einsum("ji,ik,jk->j", dd, Pi, dd) <= c.merge_maha)
            ws = w[close].sum()
            mm = (w[close, None] * m[close]).sum(0) / ws
            dm = m[close] - mm
            PP = (w[close, None, None] * (P[close] + dm[:, :, None] * dm[:, None, :])).sum(0) / ws
            Wn.append(ws); Mn.append(mm); Pn.append(PP)
            used |= close
            if len(Wn) >= c.max_comp:
                break
        w, m, P = np.array(Wn), np.array(Mn).reshape(-1, 4), np.array(Pn).reshape(-1, 4, 4)
        counts.append(int(sum(round(x) for x in w if x > c.w_extract)))
    return np.array(counts)


S1 = SM = None


def _init():
    global S1, SM
    S1 = mp_prep.load(paths.PG_RAW_SINGLE); SM = mp_prep.load(paths.PG_RAW_MULTI)


def job(args):
    band, n, seed = args
    rng = np.random.default_rng(seed)
    best = json.load(open(paths.RESULTS / "mp_tracker_best.json"))[band]
    S = S1 if n == 1 else SM
    chunks = TT.chunks_real(S, n, band, 8, rng)
    base = dict(eps_m=best["eps_m"], min_samples=best["min_samples"], birth_min_pts=best.get("birth_min_pts", 0))
    out = {"current tracker": [], "PHD": [], "PHD + split": []}
    for f, t in chunks:
        out["current tracker"].append(float((TR.run(f, t, TR.TrackerConfig(**best))[1] == n).mean()))
        out["PHD"].append(float((run(f, t, PHDConfig(**base, max_split=1)) == n).mean()))
        out["PHD + split"].append(float((run(f, t, PHDConfig(**base)) == n).mean()))
    return band, n, {k: float(np.mean(v)) if v else np.nan for k, v in out.items()}


def main():
    jobs = [(b, n, 0) for b in TT.BANDS for n in (1, 2, 3, 4, 5)]
    with Pool(4, initializer=_init) as p:
        res = p.map(job, jobs)
    tab = {}
    for band, n, d in res:
        for k, v in d.items():
            tab.setdefault(band, {}).setdefault(k, {})[n] = v
    print("share of frames with exactly N people counted (real chunks, 8 x 30 s per N and band)")
    for band, d in tab.items():
        print(f"\n{band}{'':10s}" + "".join(f"{'N=' + str(n):>8s}" for n in (1, 2, 3, 4, 5)) + f"{'mean 2-5':>10s}")
        for k, v in d.items():
            print(f"{k:21s}" + "".join(f"{v[n]:8.3f}" for n in (1, 2, 3, 4, 5)) + f"{np.mean([v[n] for n in (2, 3, 4, 5)]):10.3f}")
    json.dump(tab, open(paths.RESULTS / "mp_phd_count.json", "w"), indent=1)


if __name__ == "__main__":
    main()
