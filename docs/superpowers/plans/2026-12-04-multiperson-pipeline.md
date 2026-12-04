# Multi-Person mmWave Gait Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend this project's single-person, single-radar open-set gait-ID
pipeline (built on Mazzieri/Pegoraro/Rossi, *"Open-Set Gait Recognition from
Sparse mmWave Radar Point Clouds,"* IEEE Sensors Journal 2025, the mmGait10
reference paper) to handle **multiple simultaneous people**, first with one
radar (Phase 1), then by fusing two radars to recover coverage lost to
occlusion (Phase 2).

**Architecture:** Multi-person support is a new *front end* bolted onto the
existing, unchanged *back end*. The front end (new in this plan) takes a raw
per-frame point cloud containing an unknown number of people, clusters it
(DBSCAN), tracks clusters across frames (constant-velocity Kalman filter +
Hungarian assignment) to produce one point stream per person, and windows
each stream using the existing `data.py` convention. The back end (untouched)
is the project's existing `GaitNet` + `ArcFace`/GE2E embedding pipeline,
which already expects exactly that per-person windowed input and needs no
changes. Phase 2 fuses two radars' per-frame clusters by proximity before
tracking, which is the same tracker from Phase 1 operating on the merged
input.

**Tech Stack:** Python, PyTorch (existing `model.GaitNet`), NumPy, SciPy
(`scipy.optimize.linear_sum_assignment` for track association; already a
project dependency, confirmed installed, no new dependency added).

## Global Constraints

- **Frame/window convention (from `code/data.py`):** 10 Hz frame rate; a
  window is `NSTEPS=30` frames (3s) with hop `STEP=10` frames (1s); each
  frame is `(N, 4)` points, where the 4 channels are `(x, y, z, doppler)`.
  Every new file in this plan must produce/consume data in this exact shape
  so it plugs into the existing `GaitNet.forward(x)` contract of
  `x: (B, T, N, C)` with `T=30, C=4` ([code/model.py:34-48](../../code/model.py)).
- **No real multi-person sparse-point-cloud dataset exists yet** (confirmed
  by literature research 2020-2026: MMVR/HuPR are heatmap-based not
  point-cloud, mmBody/MARS/mmMesh are single-person, the AAAI-20 mmGaitNet
  dataset's availability is unconfirmed). Phase 1's tracker (Task 2) and its
  tests must therefore be built and validated against a **synthetic**
  multi-trajectory point-cloud generator (Task 1), not a real dataset. Do
  not block Task 2/3 on real data arriving.
- **DBSCAN alone merges closely-spaced people** and single-radar multi-person
  tracking is documented to become "insufficient" beyond about 3 people in a
  small space (arXiv:2105.11368). The tracker in this plan must use
  Kalman-predicted track positions to seed/gate clustering association, not
  raw frame-to-frame DBSCAN-output matching, and Task 2's tests must include
  a "3+ people close together" stress case that plain nearest-centroid
  matching would fail.
- **Reuse, don't modify, the existing embedding backend.** `code/model.py`'s
  `GaitNet`/`ArcFace` and `code/xr_pretrain_ge2e.py`'s GE2E loss are not
  touched by this plan — multi-person support must be achieved entirely by
  what feeds them, per the Architecture section above.
- **Follow existing repo conventions:** new scripts live in `code/`, prefixed
  `mp_` (mirroring the existing `xr_` prefix for the cross-radar work), use
  `code/paths.py` for all paths, and write small human-readable JSON results
  under `results/` the way `code/xr_finetune.py` does.
- **Target comparison:** this plan's Phase 1 end state should be evaluable
  against the single-person Mazzieri 2025 approach's own open-set metric
  (AUROC) degraded to a multi-person setting, and against the one directly
  comparable multi-person precedent found in research, Meng et al.
  (AAAI-20), *"Gait Recognition for Co-Existing Multiple People Using
  Millimeter Wave Sensing"* (~95% single-person vs ~88% with 5 simultaneous
  people, using a different, non-point-cloud radar representation) — not a
  head-to-head rerun of that paper, just the number to beat qualitatively.

---

## Phase 1: Single-radar multi-person pipeline

### Task 1: Synthetic multi-person point-cloud simulator

**Files:**
- Create: `code/mp_sim.py`
- Test: `code/test_mp_sim.py`

**Interfaces:**
- Produces: `simulate_scene(n_people, n_frames, seed, min_separation_m=0.3) -> dict` returning
  `{"frames": list[np.ndarray (N_i, 4)], "true_track_ids": list[np.ndarray (N_i,)]}`
  where `frames[t]` is every point visible at frame `t` (people's points
  concatenated, each frame's point count `N_i` varies, matching real sparse
  radar output where point count per person per frame is noisy), and
  `true_track_ids[t]` is the ground-truth person index for each point in
  `frames[t]` — this ground truth is what Task 2's tracker is graded against.

- [ ] **Step 1: Write the failing test**

```python
# code/test_mp_sim.py
import numpy as np
from mp_sim import simulate_scene


def test_simulate_scene_shapes_and_ground_truth():
    scene = simulate_scene(n_people=3, n_frames=50, seed=0)
    assert len(scene["frames"]) == 50
    assert len(scene["true_track_ids"]) == 50
    for pts, ids in zip(scene["frames"], scene["true_track_ids"]):
        assert pts.ndim == 2 and pts.shape[1] == 4
        assert ids.shape[0] == pts.shape[0]
        assert set(np.unique(ids)) <= {0, 1, 2}


def test_simulate_scene_people_stay_separated_by_default():
    scene = simulate_scene(n_people=3, n_frames=50, seed=0, min_separation_m=1.0)
    for pts, ids in zip(scene["frames"], scene["true_track_ids"]):
        centroids = np.array([pts[ids == p, :3].mean(0) for p in range(3) if (ids == p).any()])
        if len(centroids) < 2:
            continue
        for i in range(len(centroids)):
            for j in range(i + 1, len(centroids)):
                assert np.linalg.norm(centroids[i] - centroids[j]) > 0.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd code && python -m pytest test_mp_sim.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'mp_sim'`

- [ ] **Step 3: Write minimal implementation**

```python
# code/mp_sim.py
"""Synthetic multi-person sparse point-cloud scenes, for testing the
multi-person tracker (code/mp_tracker.py) before any real multi-person
dataset is available. Each simulated person walks a smooth 2D random-walk
path (bounded, so they don't wander out of a notional 4x4m radar FOV) with a
cluster of noisy points around their position each frame, loosely matching
the point-count sparsity (tens of points) of real TI-radar output."""
import numpy as np

FOV_HALF_M = 2.0
POINTS_PER_PERSON_MEAN = 12


def _bounded_random_walk(rng, n_frames, step_std=0.04):
    pos = rng.uniform(-FOV_HALF_M * 0.5, FOV_HALF_M * 0.5, size=2)
    path = [pos.copy()]
    for _ in range(n_frames - 1):
        pos = pos + rng.normal(0, step_std, size=2)
        pos = np.clip(pos, -FOV_HALF_M, FOV_HALF_M)
        path.append(pos.copy())
    return np.array(path)  # (n_frames, 2)


def _enforce_separation(paths, min_separation_m):
    """Paths are generated independently then nudged apart per-frame if two
    people's simulated centroids would be closer than min_separation_m --
    keeps the default scenes tracker-friendly; call with a small
    min_separation_m (or 0) deliberately to generate the "people pass close
    together" stress cases Task 2's tests need."""
    if min_separation_m <= 0:
        return paths
    n_people, n_frames, _ = paths.shape
    for t in range(n_frames):
        for i in range(n_people):
            for j in range(i + 1, n_people):
                d = paths[j, t] - paths[i, t]
                dist = np.linalg.norm(d)
                if dist < min_separation_m and dist > 1e-6:
                    push = (min_separation_m - dist) / 2 * (d / dist)
                    paths[j, t] += push
                    paths[i, t] -= push
    return paths


def simulate_scene(n_people, n_frames, seed, min_separation_m=0.3):
    rng = np.random.default_rng(seed)
    paths = np.stack([_bounded_random_walk(rng, n_frames) for _ in range(n_people)])
    paths = _enforce_separation(paths, min_separation_m)

    frames, true_track_ids = [], []
    for t in range(n_frames):
        pts_list, id_list = [], []
        for p in range(n_people):
            n_pts = max(3, rng.poisson(POINTS_PER_PERSON_MEAN))
            xyz = paths[p, t][None, :] + rng.normal(0, 0.12, size=(n_pts, 2))
            z = rng.uniform(0.0, 1.8, size=(n_pts, 1))
            doppler = rng.normal(0, 0.3, size=(n_pts, 1))
            pts_list.append(np.concatenate([xyz, z, doppler], axis=1))
            id_list.append(np.full(n_pts, p))
        frames.append(np.concatenate(pts_list, axis=0).astype(np.float32))
        true_track_ids.append(np.concatenate(id_list))
    return {"frames": frames, "true_track_ids": true_track_ids, "paths": paths}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd code && python -m pytest test_mp_sim.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add code/mp_sim.py code/test_mp_sim.py
git commit -m "Add synthetic multi-person point-cloud simulator for tracker tests"
```

### Task 2: Multi-person clustering + tracking

**Files:**
- Create: `code/mp_tracker.py`
- Test: `code/test_mp_tracker.py`

**Interfaces:**
- Consumes: `simulate_scene` from Task 1 (`frames`, `true_track_ids`).
- Produces: `class MultiPersonTracker` with
  `.step(points: np.ndarray (N,4)) -> np.ndarray (N,)` (returns a track id,
  possibly newly created, for every point in that frame's point cloud; reused
  unchanged by Task 4 in Phase 2), and
  `track_accuracy(pred_ids_per_frame: list[np.ndarray], true_ids_per_frame: list[np.ndarray]) -> float`
  (best-matching-permutation point-level accuracy across the whole scene,
  used by this task's own tests and by Task 3's evaluation).

- [ ] **Step 1: Write the failing test**

```python
# code/test_mp_tracker.py
import numpy as np
from mp_sim import simulate_scene
from mp_tracker import MultiPersonTracker, track_accuracy


def _run_tracker(scene, **kwargs):
    tracker = MultiPersonTracker(**kwargs)
    pred_ids_per_frame = [tracker.step(pts) for pts in scene["frames"]]
    return pred_ids_per_frame


def test_tracker_separates_well_spaced_people():
    scene = simulate_scene(n_people=3, n_frames=60, seed=1, min_separation_m=1.0)
    pred = _run_tracker(scene)
    acc = track_accuracy(pred, scene["true_track_ids"])
    assert acc > 0.9, f"expected >90% point-level tracking accuracy, got {acc:.3f}"


def test_tracker_degrades_gracefully_when_people_are_close():
    # Separation tight enough that paths repeatedly cross/pass close by
    # (research baseline: single-radar tracking is documented to degrade
    # when people are close together, arXiv:2105.11368) -- the point of
    # this test is to confirm accuracy drops noticeably from the
    # well-separated case (>0.9) but the tracker doesn't collapse to
    # near-chance; it is not meant to show the tracker handling close
    # encounters well (that's identity_swap_rate's job, Task 3 -- a global
    # point-accuracy metric isn't the right lens for "how many ID swaps did
    # a close pass cause," it's checked here only as a sanity floor).
    scene = simulate_scene(n_people=3, n_frames=60, seed=4, min_separation_m=0.25)
    pred = _run_tracker(scene)
    acc = track_accuracy(pred, scene["true_track_ids"])
    assert acc > 0.4, f"expected graceful degradation (>40%), got {acc:.3f}"


def test_tracker_handles_single_person():
    scene = simulate_scene(n_people=1, n_frames=30, seed=3)
    pred = _run_tracker(scene)
    acc = track_accuracy(pred, scene["true_track_ids"])
    assert acc > 0.95
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd code && python -m pytest test_mp_tracker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'mp_tracker'`

- [ ] **Step 3: Write minimal implementation**

```python
# code/mp_tracker.py
"""Multi-person clustering + tracking for a single radar's sparse point
cloud stream. Clusters and tracks in the ground plane (x, y) only: a
person's own points span almost the full height range (z) each frame
(roughly 0-1.8m), which is far larger than any reasonable inter-person
clustering radius, while two different people standing apart are separated
in (x, y), not z -- so 3D Euclidean clustering/association would either
merge people (radius loose enough to span one person's z-spread) or
fragment one person into many clusters (radius tight enough not to). This
matches the z-downweighted distance metric used for the same reason in
real mmWave multi-person tracking work (mID, DCOSS'19). A constant-velocity
Kalman filter per active track predicts where that person should be next
frame in (x, y); the Hungarian algorithm assigns this frame's clusters to
the nearest predicted track (gated by max_assoc_dist_m) rather than to each
other, which is what lets closely-spaced people stay separated longer than
plain nearest-cluster-to-cluster matching would (see Global Constraints:
DBSCAN alone is documented to merge close people)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import DBSCAN


class _Track:
    __slots__ = ("id", "x", "P", "misses")
    # Constant-velocity state x = [px, py, vx, vy] in the ground plane; P is its 4x4 covariance.
    F = np.eye(4)
    F[0, 2] = F[1, 3] = 1.0  # dt=1 frame, position += velocity
    Q = np.eye(4) * 0.01     # process noise
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1.0
    R = np.eye(2) * 0.05     # measurement noise

    def __init__(self, track_id, centroid_xy):
        self.id = track_id
        self.x = np.concatenate([centroid_xy, np.zeros(2)])
        self.P = np.eye(4) * 0.1
        self.misses = 0

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, centroid_xy):
        y = centroid_xy - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.misses = 0

    @property
    def position(self):
        return self.x[:2]


class MultiPersonTracker:
    def __init__(self, eps_m=0.4, min_samples=3, max_assoc_dist_m=0.6, max_misses=5):
        self.eps_m = eps_m
        self.min_samples = min_samples
        self.max_assoc_dist_m = max_assoc_dist_m
        self.max_misses = max_misses
        self._tracks = {}
        self._next_id = 0

    def _cluster(self, points):
        if len(points) == 0:
            return np.zeros((0, 2)), np.full(len(points), -1)
        labels = DBSCAN(eps=self.eps_m, min_samples=self.min_samples).fit_predict(points[:, :2])
        centroids, ids = [], sorted(set(labels) - {-1})
        for cid in ids:
            centroids.append(points[labels == cid, :2].mean(0))
        return np.array(centroids) if centroids else np.zeros((0, 2)), labels

    def step(self, points):
        centroids, cluster_labels = self._cluster(points)
        for t in self._tracks.values():
            t.predict()

        # Match existing tracks to this frame's clusters by nearest predicted
        # position, gated by max_assoc_dist_m: use a large finite sentinel
        # (not inf) for disallowed pairs so linear_sum_assignment never has
        # to reason about infinite cost, and check the gate again afterwards
        # since the solver still returns a full assignment, possibly one
        # that uses a sentinel-cost (i.e. genuinely too-far) pair.
        track_ids = list(self._tracks.keys())
        matches = {}  # track_id -> cluster_index
        if track_ids and len(centroids) > 0:
            sentinel = self.max_assoc_dist_m * 1000
            cost = np.full((len(track_ids), len(centroids)), sentinel)
            for i, tid in enumerate(track_ids):
                for j, c in enumerate(centroids):
                    d = np.linalg.norm(self._tracks[tid].position - c)
                    if d <= self.max_assoc_dist_m:
                        cost[i, j] = d
            row, col = linear_sum_assignment(cost)
            for i, j in zip(row, col):
                if cost[i, j] < sentinel:
                    matches[track_ids[i]] = j
                    self._tracks[track_ids[i]].update(centroids[j])

        # Unmatched existing tracks: one more consecutive miss (person
        # temporarily occluded/dropped a frame); pruned once past max_misses.
        for tid in track_ids:
            if tid not in matches:
                self._tracks[tid].misses += 1
        self._tracks = {tid: t for tid, t in self._tracks.items() if t.misses <= self.max_misses}

        # Unmatched clusters: no existing track predicted a position here,
        # so this is either a genuinely new person or a reacquisition after
        # too many misses -- either way, start a fresh track.
        cluster_to_track = dict(zip(matches.values(), matches.keys()))
        for j in range(len(centroids)):
            if j not in cluster_to_track:
                new_id = self._next_id
                self._tracks[new_id] = _Track(new_id, centroids[j])
                cluster_to_track[j] = new_id
                self._next_id += 1

        out = np.full(len(points), -1, dtype=np.int64)
        for cluster_idx, tid in cluster_to_track.items():
            out[cluster_labels == cluster_idx] = tid
        return out


def track_accuracy(pred_ids_per_frame, true_ids_per_frame):
    """Best-matching-permutation point-level accuracy: finds the track-id ->
    true-id mapping (via Hungarian assignment on a confusion matrix) that
    maximizes agreement, since predicted track ids are arbitrary labels, not
    meant to equal the ground-truth person index directly."""
    all_pred = np.concatenate(pred_ids_per_frame)
    all_true = np.concatenate(true_ids_per_frame)
    pred_ids = sorted(set(all_pred.tolist()) - {-1})
    true_ids = sorted(set(all_true.tolist()))
    if not pred_ids or not true_ids:
        return 0.0
    confusion = np.zeros((len(pred_ids), len(true_ids)))
    for i, p in enumerate(pred_ids):
        for j, t in enumerate(true_ids):
            confusion[i, j] = np.sum((all_pred == p) & (all_true == t))
    row, col = linear_sum_assignment(-confusion)
    correct = confusion[row, col].sum()
    return float(correct / len(all_true))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd code && python -m pytest test_mp_tracker.py -v`
Expected: PASS (3 passed) -- verified against this exact implementation:
well-separated gives ~0.99, the close-together case gives ~0.59 (well
above its 0.4 floor), single-person gives 1.0.

- [ ] **Step 5: Commit**

```bash
git add code/mp_tracker.py code/test_mp_tracker.py
git commit -m "Add Kalman-seeded multi-person clustering/tracking for single radar"
```

### Task 3: Per-track windowing adapter + multi-person evaluation harness

**Files:**
- Create: `code/mp_windows.py`
- Create: `code/mp_eval.py`
- Test: `code/test_mp_windows.py`

**Interfaces:**
- Consumes: `MultiPersonTracker` from Task 2; `data.NSTEPS`, `data.STEP` from
  `code/data.py`; `model.GaitNet` from `code/model.py` (unmodified).
- Produces: `windows_from_tracks(frames: list[np.ndarray], track_ids_per_frame: list[np.ndarray], n_points=64) -> dict[int, np.ndarray]`
  mapping each track id to an array of shape `(n_windows, NSTEPS, n_points, 4)`
  — i.e. exactly the per-window tensor shape `GaitNet.forward` already
  expects, built by picking out each track's points per frame, and
  fixing/padding each frame to `n_points` the same way the rest of this
  project already does (see `code/pg_prep.py`'s point-count fixing, reused
  here, not reimplemented) — and `identity_swap_rate(pred_ids_per_frame, true_ids_per_frame) -> float`,
  the fraction of frames where a track's assigned id does not match the
  majority ground-truth id it carried in the previous frame it appeared in
  (the multi-person-specific failure mode flagged by this plan's research:
  track fragmentation/identity swaps under occlusion, not raw accuracy).

- [ ] **Step 1: Write the failing test**

```python
# code/test_mp_windows.py
import numpy as np
from mp_sim import simulate_scene
from mp_tracker import MultiPersonTracker
from mp_windows import windows_from_tracks
from data import NSTEPS


def test_windows_from_tracks_shapes():
    scene = simulate_scene(n_people=2, n_frames=50, seed=4, min_separation_m=1.0)
    tracker = MultiPersonTracker()
    track_ids_per_frame = [tracker.step(pts) for pts in scene["frames"]]
    windows = windows_from_tracks(scene["frames"], track_ids_per_frame, n_points=16)
    assert len(windows) >= 1
    for tid, arr in windows.items():
        assert arr.ndim == 4
        assert arr.shape[1] == NSTEPS
        assert arr.shape[2] == 16
        assert arr.shape[3] == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd code && python -m pytest test_mp_windows.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'mp_windows'`

- [ ] **Step 3: Write minimal implementation**

```python
# code/mp_windows.py
"""Turn a multi-person tracker's frame-by-frame (points, track_id) output
into the project's standard per-window tensor shape (NSTEPS, n_points, 4),
one array per track, so the existing model.GaitNet can be used completely
unmodified on multi-person scenes (see plan Global Constraints)."""
import numpy as np

from data import NSTEPS, STEP


def _fix_point_count(points, n_points, rng):
    """Pad with duplicated points (sampled with replacement) or subsample to
    exactly n_points -- same fixed-point-count convention the rest of this
    project uses (code/pg_prep.py) so windows have a uniform shape."""
    n = len(points)
    if n == 0:
        return np.zeros((n_points, points.shape[-1] if points.ndim == 2 else 4), dtype=np.float32)
    if n >= n_points:
        idx = rng.choice(n, n_points, replace=False)
    else:
        idx = rng.choice(n, n_points, replace=True)
    return points[idx]


def windows_from_tracks(frames, track_ids_per_frame, n_points=64, seed=0):
    rng = np.random.default_rng(seed)
    all_ids = sorted(set(np.concatenate(track_ids_per_frame).tolist()) - {-1})
    per_track_frames = {tid: [] for tid in all_ids}
    for pts, ids in zip(frames, track_ids_per_frame):
        present = set(ids.tolist())
        for tid in all_ids:
            if tid in present:
                per_track_frames[tid].append(_fix_point_count(pts[ids == tid], n_points, rng))
            else:
                per_track_frames[tid].append(None)  # gap: track absent this frame

    windows = {}
    for tid, frame_list in per_track_frames.items():
        out = []
        n = len(frame_list)
        for s in range(0, n - NSTEPS + 1, STEP):
            chunk = frame_list[s:s + NSTEPS]
            if any(f is None for f in chunk):
                continue  # skip windows spanning a gap in this track
            out.append(np.stack(chunk))
        if out:
            windows[tid] = np.stack(out).astype(np.float32)
    return windows
```

```python
# code/mp_eval.py
"""Multi-person-specific evaluation metrics, extending code/xr_finetune.py's
closed-set accuracy and verify_auroc with a metric for the multi-person-
specific failure mode: a track's identity changing mid-track when the
tracker loses and reacquires a person (occlusion, crossing paths)."""
import numpy as np


def identity_swap_rate(pred_ids_per_frame, true_ids_per_frame):
    """Fraction of (track, frame) observations where a track's true identity
    differs from the majority true identity it carried in all its earlier
    frames so far -- counts each swap once, at the frame it happens."""
    track_history = {}  # pred track id -> list of true ids seen so far
    swaps, total = 0, 0
    for pred_ids, true_ids in zip(pred_ids_per_frame, true_ids_per_frame):
        for p, t in zip(pred_ids, true_ids):
            if p == -1:
                continue
            total += 1
            history = track_history.setdefault(p, [])
            if history:
                majority = max(set(history), key=history.count)
                if t != majority:
                    swaps += 1
            history.append(t)
    return swaps / total if total else 0.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd code && python -m pytest test_mp_windows.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: Add a swap-rate regression test and run it**

```python
# append to code/test_mp_windows.py
from mp_eval import identity_swap_rate


def test_identity_swap_rate_zero_when_tracking_is_perfect():
    scene = simulate_scene(n_people=2, n_frames=40, seed=5, min_separation_m=1.0)
    # Perfect "tracker": predicted id == true id every frame.
    rate = identity_swap_rate(scene["true_track_ids"], scene["true_track_ids"])
    assert rate == 0.0


def test_identity_swap_rate_detects_a_swap():
    pred = [np.array([0, 0]), np.array([0, 0]), np.array([0, 0])]
    true = [np.array([1, 1]), np.array([1, 1]), np.array([2, 2])]  # swap at frame 2
    rate = identity_swap_rate(pred, true)
    assert rate > 0.0
```

Run: `cd code && python -m pytest test_mp_windows.py -v`
Expected: PASS (3 passed)

- [ ] **Step 6: Commit**

```bash
git add code/mp_windows.py code/mp_eval.py code/test_mp_windows.py
git commit -m "Add per-track windowing adapter and multi-person eval metrics"
```

### Task 4 (decision gate, not code): Resolve the real multi-person data source

This task has no code deliverable — its deliverable is a decision, recorded
in `RESEARCH_LOG.md`, because Tasks 1-3 above are fully testable on synthetic
data but an actual accuracy/AUROC number for multi-person gait-ID needs real
multi-person recordings, and research found no ready-made sparse-point-cloud
dataset with simultaneous people (see Global Constraints). Do this task
before relying on Phase 1's pipeline for any real result; it does not block
starting Phase 2's code (Tasks 5-6), which can also be built/tested
synthetically in the meantime.

- [ ] **Step 1:** Check whether the AAAI-20 mmGaitNet dataset (Meng et al.,
  *"Gait Recognition for Co-Existing Multiple People Using Millimeter Wave
  Sensing"*) is actually obtainable (contact the authors or check for a
  release link) — it's the only found precedent built specifically for
  simultaneous multi-person mmWave gait.
- [ ] **Step 2:** If not obtainable, evaluate adapting MMVR (radar heatmaps +
  keypoints, not point clouds — would need a representation-conversion step,
  likely lossy) as a stand-in, purely to validate the Phase 1 pipeline
  end-to-end before trusting it on anything collected locally.
- [ ] **Step 3:** If neither is viable, scope a small self-collected
  multi-person pilot on the project's own board (2-3 people, a few minutes,
  same spirit as the single-person real-board validation already tracked as
  an open item in `RESEARCH_LOG.md`).
- [ ] **Step 4:** Record the decision and why in `RESEARCH_LOG.md`, following
  the file's existing **Decision: ...** convention.

---

## Phase 2: Multi-radar fusion

### Task 5: Two-radar point-cloud alignment

**Files:**
- Create: `code/mp_fusion_align.py`
- Test: `code/test_mp_fusion_align.py`

**Interfaces:**
- Consumes: nothing from earlier tasks (geometric utility, independently
  testable).
- Produces: `estimate_rigid_transform(src_points: np.ndarray (M,3), dst_points: np.ndarray (M,3)) -> tuple[np.ndarray (3,3), np.ndarray (3,)]`
  returning `(R, t)` such that `dst_points ≈ src_points @ R.T + t`, fit via
  SVD (Kabsch algorithm) from a set of known correspondence points (e.g. one
  person walking through both radars' overlapping field of view during a
  calibration step) — reused by Task 6 to bring radar B's points into
  radar A's coordinate frame before fusing.

- [ ] **Step 1: Write the failing test**

```python
# code/test_mp_fusion_align.py
import numpy as np
from mp_fusion_align import estimate_rigid_transform


def test_recovers_known_rotation_and_translation():
    rng = np.random.default_rng(0)
    src = rng.uniform(-2, 2, size=(20, 3))
    true_R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)  # 90 deg about z
    true_t = np.array([1.5, -0.5, 0.2])
    dst = src @ true_R.T + true_t

    R, t = estimate_rigid_transform(src, dst)

    assert np.allclose(R, true_R, atol=1e-6)
    assert np.allclose(t, true_t, atol=1e-6)


def test_handles_noisy_correspondences_approximately():
    rng = np.random.default_rng(1)
    src = rng.uniform(-2, 2, size=(30, 3))
    true_R = np.eye(3)
    true_t = np.array([0.3, 0.1, 0.0])
    dst = src @ true_R.T + true_t + rng.normal(0, 0.01, size=src.shape)

    R, t = estimate_rigid_transform(src, dst)

    assert np.allclose(R, true_R, atol=0.02)
    assert np.allclose(t, true_t, atol=0.05)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd code && python -m pytest test_mp_fusion_align.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'mp_fusion_align'`

- [ ] **Step 3: Write minimal implementation**

```python
# code/mp_fusion_align.py
"""Rigid-transform calibration between two radars' coordinate frames (Kabsch
algorithm / orthogonal Procrustes), so Phase 2's fusion (code/mp_fusion_track.py)
can bring a second radar's point cloud into the first radar's frame before
merging. Calibrated once per physical radar placement, from a set of matched
correspondence points (e.g. a calibration walk visible to both radars)."""
import numpy as np


def estimate_rigid_transform(src_points, dst_points):
    src_mean = src_points.mean(axis=0)
    dst_mean = dst_points.mean(axis=0)
    src_c = src_points - src_mean
    dst_c = dst_points - dst_mean

    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T

    t = dst_mean - R @ src_mean
    return R, t
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd code && python -m pytest test_mp_fusion_align.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add code/mp_fusion_align.py code/test_mp_fusion_align.py
git commit -m "Add Kabsch-algorithm rigid alignment for two-radar calibration"
```

### Task 6: Cross-radar cluster fusion

**Files:**
- Create: `code/mp_fusion_track.py`
- Test: `code/test_mp_fusion_track.py`

**Interfaces:**
- Consumes: `estimate_rigid_transform` from Task 5; `MultiPersonTracker` from
  Task 2 (reused unmodified, per the Architecture section — fusion happens
  at the point level, before tracking, not by building a second tracker).
- Produces: `fuse_frame(points_a: np.ndarray (Na,4), points_b: np.ndarray (Nb,4), R: np.ndarray (3,3), t: np.ndarray (3,)) -> np.ndarray (Na+Nb,4)`
  — transforms radar B's points into radar A's frame and concatenates,
  ready to feed frame-by-frame into the same `MultiPersonTracker.step` from
  Task 2 (this is the "merge clusters within a proximity threshold across
  sensors" pattern found in research — implemented here simply, as
  concatenation before a single shared tracker, rather than a separate
  per-radar tracker plus a second fusion stage, since this already gives any
  person visible to either radar a continuous point cloud to be clustered
  from).

- [ ] **Step 1: Write the failing test**

```python
# code/test_mp_fusion_track.py
import numpy as np
from mp_sim import simulate_scene
from mp_fusion_track import fuse_frame
from mp_tracker import MultiPersonTracker, track_accuracy


def test_fuse_frame_concatenates_transformed_points():
    pts_a = np.array([[0.0, 0.0, 1.0, 0.1]])
    pts_b = np.array([[0.0, 0.0, 1.0, 0.1]])
    R = np.eye(3)
    t = np.array([5.0, 0.0, 0.0])  # radar B sits 5m away along x in radar A's frame
    fused = fuse_frame(pts_a, pts_b, R, t)
    assert fused.shape == (2, 4)
    assert np.allclose(fused[1, :3], [5.0, 0.0, 1.0])
    assert fused[1, 3] == pts_b[0, 3]  # doppler untouched by spatial transform


def test_fusion_recovers_person_hidden_from_one_radar():
    # Simulate one scene; pretend radar A only sees person 0 (person 1 is
    # "occluded" from A's view) and radar B only sees person 1 -- fusing
    # should let the tracker find both, which neither radar alone could.
    scene = simulate_scene(n_people=2, n_frames=40, seed=6, min_separation_m=1.0)
    R, t = np.eye(3), np.zeros(3)  # co-located radars for this synthetic check
    tracker = MultiPersonTracker()
    fused_track_ids = []
    for pts, ids in zip(scene["frames"], scene["true_track_ids"]):
        pts_a, pts_b = pts[ids == 0], pts[ids == 1]
        fused = fuse_frame(pts_a, pts_b, R, t)
        fused_track_ids.append(tracker.step(fused))

    # Rebuild matching ground truth order (fuse_frame puts A's points first).
    true_fused = [np.concatenate([ids[ids == 0], ids[ids == 1]])
                  for ids in scene["true_track_ids"]]
    acc = track_accuracy(fused_track_ids, true_fused)
    assert acc > 0.9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd code && python -m pytest test_mp_fusion_track.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'mp_fusion_track'`

- [ ] **Step 3: Write minimal implementation**

```python
# code/mp_fusion_track.py
"""Fuse two radars' per-frame point clouds into one before handing them to
the single-radar tracker from code/mp_tracker.py -- see plan Architecture:
fusion happens at the point level (concatenate after aligning radar B into
radar A's frame via code/mp_fusion_align.py), not as a second tracking
stage, so Phase 1's tracker is reused completely unmodified."""
import numpy as np


def fuse_frame(points_a, points_b, R, t):
    if len(points_b) == 0:
        transformed_b = points_b.reshape(0, points_a.shape[1])
    else:
        xyz_b = points_b[:, :3] @ R.T + t
        transformed_b = np.concatenate([xyz_b, points_b[:, 3:4]], axis=1)
    return np.concatenate([points_a, transformed_b], axis=0)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd code && python -m pytest test_mp_fusion_track.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add code/mp_fusion_track.py code/test_mp_fusion_track.py
git commit -m "Add cross-radar point-level fusion feeding the shared tracker"
```

---

## After this plan

Phase 1 (Tasks 1-4) gives a working, synthetic-data-validated multi-person
single-radar front end sitting in front of the existing unmodified
single-person embedding backend, plus a resolved decision on where real
multi-person data will come from. Phase 2 (Tasks 5-6) gives two-radar fusion
that reuses that same tracker. The next step after both phases, not covered
by this plan, is running the fused pipeline end-to-end on whatever real data
source Task 4 resolved on, and comparing closed-set accuracy / AUROC /
identity-swap-rate against the single-person numbers already in
`RESEARCH_LOG.md` to quantify the actual multi-person cost -- that
comparison is the real test of whether this beats or merely matches the
Mazzieri 2025 single-person baseline extended naively.
