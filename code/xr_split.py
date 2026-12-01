"""Subject split and enrolment/test-tail windowing for the 77GHz->60GHz transfer
experiment on people-gait. Shared by xr_pretrain.py and xr_finetune.py so the split
and the windowing can't drift between pretraining and fine-tuning.

Enrolment/test protocol per finetune-group subject: reserve a FIXED test tail (the
last TEST_TAIL_S seconds of their 60Ghz_radar recording, in track-ingestion order,
borrowing from earlier tracks if the last one is shorter than the tail) -- identical
across all enrolment budgets, so results are comparable across budgets. The enrolment
set is the first budget_s seconds of what's left after removing the tail.
"""
import numpy as np

from data import NSTEPS, STEP

FRAME_HZ = 10
TEST_TAIL_S = 60
BUDGETS_S = [60, 120, 300]
N_FINETUNE = 15
MIN_TOTAL_S = 400   # largest budget (300s) + test tail (60s) + margin


def _subject_tracks(D, subject_id, device):
    return np.where((D["labels"] == subject_id) & (D["devices"] == device))[0].tolist()


def _track_len(D, t):
    return int(D["offsets"][t + 1] - D["offsets"][t])


def total_duration_s(D, subject_id, device):
    return sum(_track_len(D, t) for t in _subject_tracks(D, subject_id, device)) / FRAME_HZ


def both_band_ids(D):
    ids77 = set(D["labels"][D["devices"] == "77Ghz_radar"].tolist())
    ids60 = set(D["labels"][D["devices"] == "60Ghz_radar"].tolist())
    return sorted(ids77 & ids60)


def pick_finetune_subjects(D, seed, n=N_FINETUNE, min_total_s=MIN_TOTAL_S):
    cand = [v for v in both_band_ids(D) if total_duration_s(D, v, "60Ghz_radar") >= min_total_s]
    if len(cand) < n:
        raise SystemExit(f"only {len(cand)} volunteers have >= {min_total_s}s of 60Ghz data, need {n}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(cand), n, replace=False)
    return sorted(int(cand[i]) for i in chosen)


def pretrain_pool_tracks(D, finetune_subjects):
    """All 77Ghz_radar track indices belonging to subjects NOT held out for fine-tuning."""
    fs = set(finetune_subjects)
    return [t for t in range(len(D["labels"]))
            if D["devices"][t] == "77Ghz_radar" and int(D["labels"][t]) not in fs]


def _frame_ranges_from_tail(D, tracks, tail_frames):
    """Walk tracks from the end, collecting local (track, start, end) ranges that sum
    to tail_frames. Returns (ranges in chronological order, frames still missing)."""
    tail_ranges, need = [], tail_frames
    for t in reversed(tracks):
        if need <= 0:
            break
        L = _track_len(D, t)
        take = min(L, need)
        tail_ranges.append((t, L - take, L))
        need -= take
    tail_ranges.reverse()
    return tail_ranges, need


def _remaining_ranges(D, tracks, tail_ranges):
    """Everything in `tracks` strictly before the tail, in chronological order."""
    if not tail_ranges:
        return [(t, 0, _track_len(D, t)) for t in tracks]
    first_tail_track, tail_local_start, _ = tail_ranges[0]
    out = []
    for t in tracks:
        if t == first_tail_track:
            if tail_local_start > 0:
                out.append((t, 0, tail_local_start))
            break
        out.append((t, 0, _track_len(D, t)))
    return out


def _take_from_front(ranges, frames_needed):
    out, need = [], frames_needed
    for (t, s, e) in ranges:
        if need <= 0:
            break
        take = min(e - s, need)
        out.append((t, s, s + take))
        need -= take
    return out, need


def build_windows_from_ranges(D, ranges):
    """Like data.build_windows, but scoped to an explicit [start, end) slice of each
    track instead of the whole track."""
    out = []
    for (t, s, e) in ranges:
        base = int(D["offsets"][t])
        n = e - s
        for off in range(0, n - NSTEPS + 1, STEP):
            out.append((t, base + s + off))
    return np.array(out, np.int64) if out else np.zeros((0, 2), np.int64)


def enrol_test_windows(D, subject_id, budget_s, device="60Ghz_radar"):
    """device is overridable for the same-radar (77Ghz->77Ghz, new people) control
    experiment -- the real cross-radar comparison always uses the default 60Ghz_radar."""
    tracks = _subject_tracks(D, subject_id, device)
    tail_ranges, tail_deficit = _frame_ranges_from_tail(D, tracks, TEST_TAIL_S * FRAME_HZ)
    if tail_deficit > 0:
        raise SystemExit(f"subject {subject_id}: not enough {device} data for the "
                          f"{TEST_TAIL_S}s test tail ({tail_deficit} frames short)")
    remaining = _remaining_ranges(D, tracks, tail_ranges)
    enrol_ranges, enrol_deficit = _take_from_front(remaining, budget_s * FRAME_HZ)
    if enrol_deficit > 0:
        raise SystemExit(f"subject {subject_id}: not enough {device} data for a {budget_s}s "
                          f"enrolment budget after reserving the test tail "
                          f"({enrol_deficit} frames short)")
    return build_windows_from_ranges(D, enrol_ranges), build_windows_from_ranges(D, tail_ranges)
