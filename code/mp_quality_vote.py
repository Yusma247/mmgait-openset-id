"""Quality-weighted naming on cached model outputs (CPU, no training).

mp_inference.py names the tracks of a 30 s chunk one-to-one from each track's MEAN window log-probability, and
accumulates names over a span with votes = number of windows. Here every window gets a weight instead, and both
the track score and its vote use it:
  uniform     every window counts the same (= mp_inference.py; sanity check)
  points      mean points per frame in the window (sparse windows are the unreliable ones, mp_cpu_tests T4)
  conf        the window's top softmax probability
  margin      top-1 minus top-2 log-probability
  points*conf product of the two
  drop<N      uniform, but windows with fewer than N points per frame are ignored (unless a track has no other)
Inspired by quality-aware set aggregation in face recognition (PFE, Shi & Jain ICCV 2019; CAFace, NeurIPS 2022).

Reported: real and composite scenes, true N, 48 identities, set recall per span (mean per scene, then per N,
then mean over N=2-5), on all scenes and on each group half (mp_core.group_half) so a choice made on one half
can be checked on the other.

python mp_quality_vote.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from mp_core import MIN_CHUNK_WINDOWS, chunk_ids, chunk_units, group_half, window_logp

SPANS = {"30 s": 1, "60 s": 2, "120 s": 4, "whole recording": 10 ** 9}


def weights(lp, pts):
    p = np.exp(lp)
    top2 = np.sort(lp, 1)[:, -2:]
    out = {"uniform": np.ones(len(lp)), "points": pts, "conf": p.max(1), "margin": top2[:, 1] - top2[:, 0]}
    out["points*conf"] = pts * p.max(1)
    for n in (8, 12, 16):
        out[f"drop<{n}"] = (pts >= n).astype(float)
    return out


def scene_recall(T, win, lp, classes, W):
    """set recall per (scene, weight, span) with true N, 48 identities; W = {name: per-window weight}"""
    cidx = {c: i for i, c in enumerate(classes)}
    scene, chunk = chunk_ids(T, win)
    half = group_half(T)

    rows = []
    for s in np.unique(scene):
        ws = np.where(scene == s)[0]
        kind, n = int(T["scene_kind"][s]), int(T["scene_n"][s])
        true = {cidx[int(v)] for v in T["scene_ids"][s].split("_") if int(v) in cidx}
        if not true:
            continue
        chunks = []
        for c in np.unique(chunk[ws]):
            wc = ws[chunk[ws] == c]
            if len(wc) < MIN_CHUNK_WINDOWS:
                continue
            units = chunk_units(win, wc, n, MIN_CHUNK_WINDOWS)
            if units:
                chunks.append(units)
        if not chunks:
            continue
        for wname, w in W.items():
            votes = np.zeros((len(chunks), len(classes)))
            for ci, units in enumerate(chunks):
                ww = [w[u] if w[u].sum() > 0 else np.ones(len(u)) for u in units]     # a track keeps its windows
                C = np.stack([(lp[u] * wu[:, None]).sum(0) / wu.sum() for u, wu in zip(units, ww)])
                ri, cj = linear_sum_assignment(-C)
                for i, j in zip(ri, cj):
                    votes[ci, j] += ww[i].sum()
            for span, L in SPANS.items():
                rec = []
                for a0 in range(0, len(chunks), L):
                    tot = votes[a0:a0 + L].sum(0)
                    top = {int(i) for i in np.argsort(-tot)[:n] if tot[i] > 0}
                    rec.append(len(true & top) / len(true))
                rows.append(dict(scene=int(s), kind=kind, n=n, half=int(half[s]), weight=wname, span=span,
                                 recall=float(np.mean(rec))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_quality_vote.json"))
    a = ap.parse_args()
    dev = torch.device("cpu")
    T = M.load(a.tracks); F = M.Frames(T, dev)
    band = torch.load(a.model, map_location="cpu")["band"]
    win = M.build_windows(T, np.where((T["trk_band"] == band) & (T["trk_kind"] > 0))[0])
    lp, classes, _ = window_logp(a.model, T, F, win, dev)            # same window list as mp_inference: cached
    del F
    pts = T["cnt"][win[:, 1:2] + np.arange(M.NSTEPS)[None]].astype(float).mean(1)
    W = weights(lp, pts)
    df = scene_recall(T, win, lp, classes, W)
    df = df[df.n >= 2]
    res = {"model": os.path.basename(a.model), "band": band}
    for kind, name in ((2, "REAL"), (1, "COMPOSITE")):
        spans = list(SPANS) if kind == 2 else ["30 s", "60 s"]
        for subset, sel in (("all", df.kind == kind), ("half 0", (df.kind == kind) & (df.half == 0)),
                            ("half 1", (df.kind == kind) & (df.half == 1))):
            g = df[sel].groupby(["weight", "span", "n"]).recall.mean().groupby(["weight", "span"]).mean().unstack()
            g = g[spans].loc[list(W)]
            base = g.loc["uniform"]
            print(f"\n{name} scenes ({subset}), set recall, true N, mean over N=2-5"
                  + ("" if subset == "all" else "   (change vs uniform in brackets)"))
            show = g.round(3).astype(str) if subset == "all" else \
                g.round(3).astype(str) + " (" + (g - base).round(3).map(lambda v: f"{v:+.3f}") + ")"
            print(show.to_string())
            res[f"{name}|{subset}"] = g.round(4).to_dict(orient="index")
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
