"""Estimate how many people are present from IDENTITY evidence, not from the track count (CPU).

The tracker under-counts crowds (merged people make one track). Instead, every track alive in a
30 s chunk is named one-to-one (any number of tracks, up to MAX_UNITS); over a span the votes per
identity are summed, and N is the number of identities that are named persistently:
  rel    identities with at least theta x the votes of the top identity
  chunks identities named in at least phi of the span's chunks
The threshold is chosen on EVEN scenes and reported on ODD scenes, next to the track-count estimate.

python mp_count_evidence.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from mp_error_analysis import CHUNK_S, window_logp

MAX_UNITS = 6
MIN_WIN = 3


def cached_logp(model, tracks, dev):
    cache = paths.RESULTS / "runs_mp" / ("cache_real_" + os.path.basename(model).replace(".pt", ".npz"))
    T = M.load(tracks)
    band = torch.load(model, map_location="cpu")["band"]
    win = M.build_windows(T, np.where((T["trk_band"] == band) & (T["trk_kind"] == 2))[0])
    if cache.exists():
        d = np.load(cache)
        if len(d["lp"]) == len(win):
            return T, win, d["lp"], list(d["classes"])
    lp, classes, _ = window_logp(model, T, M.Frames(T, dev), win, dev)
    np.savez(cache, lp=lp.astype(np.float32), classes=np.array(classes))
    return T, win, lp, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--span", type=float, default=120.0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T, win, lp, classes = cached_logp(a.model, a.tracks, dev)
    cidx = {c: i for i, c in enumerate(classes)}
    scene = T["trk_scene"][win[:, 0]]
    wt = T["t"][win[:, 1]]
    L = max(1, int(round(a.span / CHUNK_S)))
    spans = []
    for s in np.unique(scene):
        ws = np.where(scene == s)[0]
        n = int(T["scene_n"][s])
        true = {cidx[int(v)] for v in T["scene_ids"][s].split("_") if int(v) in cidx}
        ch = ((wt[ws] - wt[ws].min()) // CHUNK_S).astype(int)
        cks = sorted(np.unique(ch))
        V, named, ntr = np.zeros((len(cks), len(classes))), np.zeros((len(cks), len(classes))), np.zeros(len(cks))
        for k, c in enumerate(cks):
            wc = ws[ch == c]
            units = [wc[win[wc, 0] == t] for t in np.unique(win[wc, 0])]
            units = sorted([u for u in units if len(u) >= MIN_WIN], key=len, reverse=True)[:MAX_UNITS]
            if not units:
                continue
            C = np.stack([lp[u].mean(0) for u in units])
            for i, j in zip(*linear_sum_assignment(-C)):
                V[k, j] += len(units[i]); named[k, j] = 1
            # track-count estimate: median number of tracks alive per second (as in mp_inference.py)
            alive = pd.Series(win[wc, 0]).groupby(np.round(wt[wc]).astype(int)).nunique()
            ntr[k] = alive.median()
        for a0 in range(0, len(cks), L):
            spans.append(dict(scene=int(s), n=n, true=true, votes=V[a0:a0 + L].sum(0),
                              named=named[a0:a0 + L].mean(0), n_track=int(np.clip(round(np.median(ntr[a0:a0 + L])), 1, 6))))

    def est(sp, rule, th):
        if rule == "track count":
            return sp["n_track"]
        if rule == "rel":
            v = sp["votes"]; return int(max(1, (v >= th * v.max()).sum())) if v.max() > 0 else 1
        return int(max(1, (sp["named"] >= th).sum()))

    def score(sp_list, rule, th):
        r = []
        for sp in sp_list:
            k = est(sp, rule, th)
            top = set(np.argsort(-sp["votes"])[:k].tolist())
            hit = len(sp["true"] & top)
            r.append(dict(n=sp["n"], n_ok=float(k == sp["n"]), n_err=k - sp["n"],
                          recall=hit / max(len(sp["true"]), 1), precision=hit / k))
        return pd.DataFrame(r)

    even = [s for s in spans if s["scene"] % 2 == 0 and s["n"] >= 2]
    odd = [s for s in spans if s["scene"] % 2 == 1 and s["n"] >= 2]
    grids = {"rel": np.round(np.arange(0.05, 0.8, 0.05), 2), "chunks": np.round(np.arange(0.1, 1.0, 0.05), 2)}
    choice = {"track count": None}
    for rule, grid in grids.items():
        # tune on even scenes: maximise the share of spans with the right N (ties: higher F1)
        best = max(grid, key=lambda th: (score(even, rule, th).n_ok.mean(),
                                         score(even, rule, th)[["recall", "precision"]].mean().mean()))
        choice[rule] = float(best)
    print(f"{os.path.basename(a.model)}: {len(even)} even / {len(odd)} odd spans of {a.span:g} s; "
          f"thresholds tuned on even: {choice}")
    out = {}
    for rule, th in choice.items():
        d = score(odd, rule, th)
        g = d.groupby("n")[["n_ok", "n_err", "recall", "precision"]].mean()
        g.loc["mean 2-5"] = g.mean()
        print(f"\nODD scenes, N from {rule}" + (f" (threshold {th})" if th is not None else ""))
        print(g.round(3).to_string())
        out[rule] = dict(threshold=th, table=g.round(4).to_dict())
    d = score(odd, "rel", 0)  # reference: true N
    ref = []
    for sp in odd:
        top = set(np.argsort(-sp["votes"])[:sp["n"]].tolist())
        ref.append(dict(n=sp["n"], recall=len(sp["true"] & top) / max(len(sp["true"]), 1)))
    g = pd.DataFrame(ref).groupby("n").recall.mean()
    print("\nreference, TRUE N given: recall by N " + " ".join(f"{v:.3f}" for v in g.values) + f"  mean {g.mean():.3f}")
    out["true N recall"] = g.round(4).to_dict()
    json.dump(out, open(paths.RESULTS / "mp_count_evidence.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
