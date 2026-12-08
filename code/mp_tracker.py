"""Multi-person tracker for one radar's sparse point-cloud stream.

Design (literature: Pegoraro & Rossi 2021 IEEE Access; Zhao et al. mID 2019; hybrid
DBSCAN+EM splitting, Liu et al.):
  - cluster in the ground plane (x, y) only: one person's points span ~1.8 m in z,
    more than any sensible inter-person radius;
  - constant-velocity Kalman filter per track, dt from the real timestamps;
  - Hungarian assignment of clusters to predicted tracks, with a distance gate;
  - track confirmation by m hits in the last n frames (suppresses ghost tracks), and
    deletion after max_miss_s seconds without a hit;
  - SPLIT (variant "full"): when one cluster is the best match of >= 2 confirmed
    tracks (people walking close together merge into one DBSCAN cluster, the
    dominant failure in the audit), its points are divided between those tracks
    by nearest predicted position, and the frame is flagged as shared for them;
  - MERGE: two confirmed tracks staying closer than merge_m for merge_frames frames
    are duplicates; the younger one is removed.

variant="simple" turns off confirmation, splitting and merging (baseline: plain
DBSCAN + Kalman + Hungarian, like mmGaitNet's front end).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN


@dataclass
class TrackerConfig:
    variant: str = "full"          # "full" | "simple"
    eps_m: float = 0.4
    min_samples: int = 4
    gate_m: float = 0.8            # max cluster-to-prediction distance for a match
    confirm_m: int = 5             # hits needed ...
    confirm_n: int = 10            # ... within the last n frames
    max_miss_s: float = 1.5        # delete after this long without a hit
    merge_m: float = 0.25
    merge_frames: int = 10
    q_acc: float = 2.0             # process noise (m/s^2) of the CV model
    r_m: float = 0.15              # centroid measurement noise (m)
    drop_static: bool = False      # ignore zero-Doppler points when clustering
    birth_min_pts: int = 0         # new tracks only from clusters with >= this many points
                                   # (multipath ghosts are small clusters)


class _Track:
    def __init__(self, tid, xy, t, cfg):
        self.id, self.cfg = tid, cfg
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([cfg.r_m ** 2, cfg.r_m ** 2, 1.0, 1.0])
        self.t_last = t
        self.hits = [1]            # 1/0 per frame since birth (last confirm_n kept)
        self.confirmed = cfg.variant == "simple"
        self.age = 0
        self.close_count = {}      # other track id -> consecutive close frames

    def predict(self, dt):
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        q = self.cfg.q_acc ** 2
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q
        self.age += 1

    def update(self, xy, t):
        H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + np.eye(2) * self.cfg.r_m ** 2
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (xy - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.t_last = t

    def mark(self, hit):
        self.hits = (self.hits + [int(hit)])[-self.cfg.confirm_n:]
        if not self.confirmed and sum(self.hits) >= self.cfg.confirm_m:
            self.confirmed = True

    @property
    def pos(self):
        return self.x[:2]


class MultiPersonTracker:
    def __init__(self, cfg=None):
        self.cfg = cfg or TrackerConfig()
        self.tracks = {}
        self.next_id = 0
        self.t_prev = None

    def _cluster(self, pts):
        c = self.cfg
        use = np.ones(len(pts), bool)
        if c.drop_static and pts.shape[1] > 3:
            use = pts[:, 3] != 0
        lab = np.full(len(pts), -1)
        if use.sum() >= c.min_samples:
            lab[use] = DBSCAN(eps=c.eps_m, min_samples=c.min_samples).fit_predict(pts[use, :2])
        ids = sorted(set(lab.tolist()) - {-1})
        cents = np.array([pts[lab == k, :2].mean(0) for k in ids]).reshape(-1, 2)
        lab = np.array([ids.index(v) if v >= 0 else -1 for v in lab]) if ids else lab
        return lab, cents

    def step(self, pts, t):
        """pts: (n, >=2) points of one frame (x, y first); t: time in seconds.
        Returns (point_track_ids (n,), info) where point ids are -1 for unassigned
        points and for tentative tracks; info = dict(confirmed=[ids present or
        coasting], shared={track id: True if its points came from a split cluster})."""
        c = self.cfg
        dt = 0.1 if self.t_prev is None else max(1e-3, min(t - self.t_prev, 1.0))
        self.t_prev = t
        for tr in self.tracks.values():
            tr.predict(dt)
        lab, cents = self._cluster(pts)
        tids = list(self.tracks)
        out = np.full(len(pts), -1, np.int64)
        shared = {}
        matched_tr, matched_cl = {}, set()

        if tids and len(cents):
            D = np.linalg.norm(np.array([self.tracks[i].pos for i in tids])[:, None] - cents[None], axis=2)
            if c.variant == "full":
                # split clusters claimed by >= 2 confirmed tracks
                conf = [k for k, i in enumerate(tids) if self.tracks[i].confirmed]
                best = {k: int(np.argmin(D[k])) for k in conf if D[k].min() <= c.gate_m}
                by_cl = {}
                for k, j in best.items():
                    by_cl.setdefault(j, []).append(k)
                for j, ks in by_cl.items():
                    if len(ks) < 2:
                        continue
                    m = lab == j
                    P = np.array([self.tracks[tids[k]].pos for k in ks])
                    near = np.argmin(np.linalg.norm(pts[m, None, :2] - P[None], axis=2), axis=1)
                    idx = np.where(m)[0]
                    for a, k in enumerate(ks):
                        sel = idx[near == a]
                        if len(sel) == 0:
                            continue
                        tr = self.tracks[tids[k]]
                        tr.update(pts[sel, :2].mean(0), t)
                        out[sel] = tr.id
                        matched_tr[tr.id] = True; shared[tr.id] = True
                    matched_cl.add(j)
            # Hungarian on the rest
            rows = [k for k, i in enumerate(tids) if i not in matched_tr]
            cols = [j for j in range(len(cents)) if j not in matched_cl]
            if rows and cols:
                sub = D[np.ix_(rows, cols)]
                big = c.gate_m * 1e3
                cost = np.where(sub <= c.gate_m, sub, big)
                # confirmed tracks get priority over tentative ones
                for a, k in enumerate(rows):
                    if not self.tracks[tids[k]].confirmed:
                        cost[a] = np.where(cost[a] < big, cost[a] + c.gate_m, big)
                r, q = linear_sum_assignment(cost)
                for a, b in zip(r, q):
                    if cost[a, b] >= big:
                        continue
                    tr = self.tracks[tids[rows[a]]]
                    j = cols[b]
                    tr.update(cents[j], t)
                    out[lab == j] = tr.id
                    matched_tr[tr.id] = True; matched_cl.add(j)

        for i in tids:
            self.tracks[i].mark(i in matched_tr)
        # births
        for j in range(len(cents)):
            if j not in matched_cl and (lab == j).sum() >= c.birth_min_pts:
                tr = _Track(self.next_id, cents[j], t, c)
                self.tracks[tr.id] = tr
                out[lab == j] = tr.id
                self.next_id += 1
        # deaths
        self.tracks = {i: tr for i, tr in self.tracks.items() if t - tr.t_last <= c.max_miss_s}
        # merges
        if c.variant == "full":
            conf = [tr for tr in self.tracks.values() if tr.confirmed]
            drop = set()
            for a in range(len(conf)):
                for b in range(a + 1, len(conf)):
                    A, B = conf[a], conf[b]
                    close = np.linalg.norm(A.pos - B.pos) < c.merge_m
                    n = A.close_count.get(B.id, 0) + 1 if close else 0
                    A.close_count[B.id] = n
                    if n >= c.merge_frames:
                        drop.add(max(A.id, B.id))   # younger = larger id
            for i in drop:
                self.tracks.pop(i, None)
        conf_ids = {i for i, tr in self.tracks.items() if tr.confirmed}
        out[~np.isin(out, list(conf_ids))] = -1
        return out, dict(confirmed=sorted(conf_ids), shared=shared)


def run(frames, times, cfg=None):
    """Track a whole segment. Returns list of per-frame point id arrays and the
    number of confirmed tracks alive per frame."""
    trk = MultiPersonTracker(cfg)
    ids, n_conf = [], []
    shared = []
    for f, t in zip(frames, times):
        o, info = trk.step(f, t)
        ids.append(o); n_conf.append(len(info["confirmed"])); shared.append(info["shared"])
    return ids, np.array(n_conf), shared
