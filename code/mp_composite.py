"""Train/validation split of the single-person recordings, and composite scenes
built from the validation parts (exact per-point identity labels).

Split: the last VAL_FRAC of every single-person recording's frames (in time order)
is validation; the rest is training. Composite scenes only ever use validation
frames, so a model trained on the training part never saw them.

Composite: N different people from the same room and band, each contributing their
real, uncentred validation frames (their real walking paths -> real crossings),
overlaid frame by frame at 10 Hz. Each recording already contains its own room
clutter, so clutter is N times denser than in a real scene (pessimistic), while
occlusion between people is absent (optimistic). If the band has a point cap
(77 GHz: 64/frame), the overlaid frame is randomly subsampled to it, mimicking
the saturation the audit measured in real multi-person scenes.
"""
import numpy as np

VAL_FRAC = 0.15
POINT_CAP = {"77Ghz_radar": 64, "60Ghz_radar": 100, "fused": 164}


def rec_frame_index(S, r):
    """Global frame indices of recording r, in time order (segments concatenated)."""
    segs = np.where(S["seg_rec"] == r)[0]
    return np.concatenate([np.arange(S["seg_off"][j], S["seg_off"][j + 1]) for j in segs]) \
        if len(segs) else np.zeros(0, np.int64)


def split_frames(S, r):
    """(train_frame_idx, val_frame_idx) of single-person recording r."""
    idx = rec_frame_index(S, r)
    cut = int(round(len(idx) * (1 - VAL_FRAC)))
    return idx[:cut], idx[cut:]


def frame_seg(S):
    """Segment id of every frame (to know where time gaps are)."""
    return np.repeat(np.arange(len(S["seg_off"]) - 1), np.diff(S["seg_off"]))


def frame_points(S, i):
    return S["P"][S["frame_off"][i]:S["frame_off"][i + 1]].astype(np.float32)


def make_composite(S, recs, n_frames, rng, cap=None, start=None):
    """Overlay the validation frames of single-person recordings `recs` (one per
    person). Returns frames (list of (n,5)), times (n_frames,), labels (list of (n,)
    global person ids per point)."""
    vals = [split_frames(S, r)[1] for r in recs]
    L = min(len(v) for v in vals)
    n_frames = min(n_frames, L)
    starts = [rng.integers(0, len(v) - n_frames + 1) if start is None else start for v in vals]
    frames, labels = [], []
    for k in range(n_frames):
        ps, ls = [], []
        for r, v, s in zip(recs, vals, starts):
            p = frame_points(S, v[s + k])
            ps.append(p); ls.append(np.full(len(p), int(S["rec_label"][r])))
        p, l = np.concatenate(ps), np.concatenate(ls)
        if cap is not None and len(p) > cap:
            keep = rng.choice(len(p), cap, replace=False)
            p, l = p[keep], l[keep]
        frames.append(p); labels.append(l)
    return frames, np.arange(n_frames) * 0.1, labels


def pick_people(S, band, room, n, rng):
    """n single-person recordings of n different people, same band and room."""
    cand = [r for r in range(len(S["rec_file"]))
            if S["rec_device"][r] == band and S["rec_room"][r] == room]
    by_person = {}
    for r in cand:
        by_person.setdefault(int(S["rec_label"][r]), []).append(r)
    people = rng.choice(sorted(by_person), n, replace=False)
    return [by_person[p][rng.integers(len(by_person[p]))] for p in people]
