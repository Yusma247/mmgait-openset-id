"""Is it gait or the session? Two tests that need no training (CPU).

1. Frame order. The same windows are fed (a) as recorded, (b) with the 30 frames shuffled, and
   (c) as one frame repeated 30 times. Shuffling destroys the walking rhythm but keeps body size,
   point spread and reflectivity; a frozen frame removes all motion. If accuracy barely drops, the
   model is using static appearance (clothes, body shape, session), not the gait cycle.
2. Time gap. In the real group recordings, is a person found as often when their solo (enrolment)
   recordings were made hours or days before as when they were made minutes before? A large drop
   with time means the model leans on session-specific cues.

Scored as in mp_inference.py: tracks named one-to-one per 30 s, votes summed over --span seconds,
true N. python mp_session_tests.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch

import mp_data as M
import paths

from mp_core import CHUNK_S, MIN_CHUNK_WINDOWS, assign, chunk_units, window_logp


def span_hits(T, win, lp, classes, span_s):
    """per (scene, span, person present): was the person among the top-N voted identities?"""
    cidx = {c: i for i, c in enumerate(classes)}
    scene = T["trk_scene"][win[:, 0]]
    wt = T["t"][win[:, 1]]
    L = max(1, int(round(span_s / CHUNK_S)))
    out = []
    for s in np.unique(scene):
        ws = np.where(scene == s)[0]
        n = int(T["scene_n"][s])
        people = [int(v) for v in T["scene_ids"][s].split("_") if int(v) in cidx]
        if not people:
            continue
        ch = ((wt[ws] - wt[ws].min()) // CHUNK_S).astype(int)
        chunks = sorted(np.unique(ch))
        votes = np.zeros((len(chunks), len(classes)))
        for k, c in enumerate(chunks):
            wc = ws[ch == c]
            if len(wc) < MIN_CHUNK_WINDOWS:
                continue
            units = chunk_units(win, wc, n, MIN_CHUNK_WINDOWS)       # same unit rule as the other scripts
            if not units:
                continue
            ids, _ = assign(units, lp, np.arange(len(classes)))
            for i, j in ids.items():
                votes[k, j] += len(units[i])
        for a in range(0, len(chunks), L):
            tot = votes[a:a + L].sum(0)
            top = {classes[i] for i in np.argsort(-tot)[:n] if tot[i] > 0}
            t_span = float(wt[ws][np.isin(ch, chunks[a:a + L])].min())
            for p in people:
                out.append(dict(scene=int(s), n=n, person=p, t=t_span, hit=float(p in top)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--span", type=float, default=120.0)
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_session_tests.json"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location="cpu")
    classes = list(ck["classes"]); band = ck["band"]
    T = M.load(a.tracks); F = M.Frames(T, dev)
    is_band = T["trk_band"] == band
    va = M.build_windows(T, np.where(is_band & (T["trk_kind"] == 0) & (T["trk_split"] == 1))[0], step=M.NSTEPS)
    va = va[np.isin(T["trk_label"][va[:, 0]], classes)]
    y_va = T["trk_label"][va[:, 0]]
    real = M.build_windows(T, np.where(is_band & (T["trk_kind"] == 2))[0])
    res = dict(model=os.path.basename(a.model), band=band, span_s=a.span)

    # ---- 1. frame order --------------------------------------------------------------
    print(f"{band}: {len(va)} solo validation windows, {len(real)} real group windows, span {a.span:g} s")
    rows, hits = [], {}
    for mode in ("as recorded", "shuffled", "frozen"):
        acc = float((np.array(classes)[window_logp(a.model, T, F, va, dev, mode)[0].argmax(1)] == y_va).mean())
        h = span_hits(T, real, window_logp(a.model, T, F, real, dev, mode)[0], classes, a.span)
        hits[mode] = h
        rec = h[h.n >= 2].groupby("n").hit.mean()
        rows.append(dict(input=mode, solo_window_acc=acc, **{f"real N={k}": v for k, v in rec.items()},
                         real_mean_2to4=float(rec.loc[[2, 3, 4]].mean())))
        print(f"  {mode:12s} solo window acc {acc:.3f} | real set recall N=2..5 "
              + " ".join(f"{v:.3f}" for v in rec.values) + f" | mean N=2-4 {rows[-1]['real_mean_2to4']:.3f}")
    res["frame_order"] = rows
    print(f"  chance: solo {1 / len(classes):.3f}")

    # ---- 2. time gap between enrolment and the group recording -----------------------
    au = pd.read_csv(paths.RESULTS / "mp_audit_files.csv", dtype={"stem": str})
    au = au[au.device == band]
    solo = au[au.n == 1]
    # solo recordings per (person, room): the gap is measured to a solo walk in the SAME room, otherwise a long
    # gap would mostly mean "enrolled in the other room" (room and time are confounded)
    solo_t = {(int(s), r): g.t_start.values for (s, r), g in solo.groupby(["stem", "room"])}
    grp = au[au.n > 1].set_index(["room", "n", "route", "stem"]).t_start
    h = hits["as recorded"].copy()
    h["t0"] = [grp.get((T["scene_room"][s], int(T["scene_n"][s]), T["scene_route"][s], T["scene_ids"][s]), np.nan)
               for s in h.scene]
    # T["t"] is seconds since the recording start in the tracker output; use the file start as the clock
    h["room"] = [str(T["scene_room"][s]) for s in h.scene]
    h["same_room_solo"] = [(p, r) in solo_t for p, r in zip(h.person, h.room)]
    h["gap_h"] = [np.min(np.abs(solo_t[(p, r)] - t0)) / 3600 if (p, r) in solo_t and np.isfinite(t0) else np.nan
                  for p, r, t0 in zip(h.person, h.room, h.t0)]
    # cross-room inside the group recordings: people whose only solo walks are in the OTHER room
    hr = h[h.n <= 4]
    xr = hr.groupby("same_room_solo").agg(recall=("hit", "mean"), spans=("hit", "size"), people=("person", "nunique"))
    print(f"\n2a. found in a group recording (N=2-4, {a.span:g} s spans), by where the person was enrolled")
    print("   " + xr.rename(index={True: "solo walk in this room", False: "solo walks only in the other room"})
          .round(3).to_string().replace("\n", "\n   "))
    res["enrolled_room"] = {("same room" if k else "other room only"): dict(v) for k, v in xr.round(4).iterrows()}
    h = hr.dropna(subset=["gap_h"]).copy()
    bins = [0, 1, 6, 24, 200]
    h["gap"] = pd.cut(h.gap_h, bins, right=False, labels=["< 1 h", "1-6 h", "6-24 h", "> 1 day"])
    g = h.groupby("gap", observed=True).agg(recall=("hit", "mean"), spans=("hit", "size"),
                                              people=("person", "nunique"))
    print(f"\n2b. time between the person's nearest solo recording IN THE SAME ROOM and the group recording "
          f"(N=2-4, {a.span:g} s spans)")
    print("   " + g.round(3).to_string().replace("\n", "\n   "))
    # within-person: people seen both near (<6 h) and far (>=6 h)
    h["far"] = h.gap_h >= 6
    pp = h.groupby(["person", "far"]).hit.mean().unstack()
    both = pp.dropna()
    if len(both):
        print(f"   same people near vs far ({len(both)} people seen at both): "
              f"near {both[False].mean():.3f}  far {both[True].mean():.3f}")
    res["time_gap"] = {str(k): dict(v) for k, v in g.round(4).iterrows()}
    res["within_person"] = dict(people=int(len(both)), near=float(both[False].mean()) if len(both) else None,
                                far=float(both[True].mean()) if len(both) else None)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("->", a.out)


if __name__ == "__main__":
    main()
