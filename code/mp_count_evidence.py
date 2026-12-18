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

import mp_data as M
import paths
from mp_core import CHUNK_S, assign, group_half, window_logp

MAX_UNITS = 6
MIN_WIN = 3


def cached_logp(model, tracks, dev):
    T = M.load(tracks)
    band = torch.load(model, map_location="cpu")["band"]
    win = M.build_windows(T, np.where((T["trk_band"] == band) & (T["trk_kind"] == 2))[0])
    lp, classes, _ = window_logp(model, T, M.Frames(T, dev), win, dev)     # cached in results/cache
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
            ids, _ = assign(units, lp, np.arange(len(classes)))
            for i, j in ids.items():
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
            r.append(dict(scene=sp["scene"], n=sp["n"], n_ok=float(k == sp["n"]), n_err=k - sp["n"],
                          recall=hit / max(len(sp["true"]), 1), precision=hit / k))
        # mean per scene first, then per N (as mp_inference.py), so long recordings do not dominate
        return pd.DataFrame(r).groupby(["n", "scene"]).mean().reset_index()

    # two-fold, GROUP-disjoint: thresholds tuned on one half of the groups are tested on the other half and
    # vice versa (re-recordings of a group never sit on both sides), and the two test halves are pooled
    half = group_half(T)
    folds = [[sp for sp in spans if half[sp["scene"]] == h and sp["n"] >= 2] for h in (0, 1)]
    grids = {"rel": np.round(np.arange(0.05, 0.8, 0.05), 2), "chunks": np.round(np.arange(0.1, 1.0, 0.05), 2)}
    choice = {"track count": [None, None]}
    for rule, grid in grids.items():
        # maximise the share of scenes with the right N (ties: higher mean of recall and precision)
        choice[rule] = [float(max(grid, key=lambda th: (score(f, rule, th).n_ok.mean(),
                                                        score(f, rule, th)[["recall", "precision"]].mean().mean())))
                        for f in folds]
    print(f"{os.path.basename(a.model)}: {len(folds[0])} / {len(folds[1])} spans of {a.span:g} s in the two group halves; "
          f"thresholds (tuned on half 0, half 1): {choice}")
    out = {}
    for rule, th in choice.items():
        d = pd.concat([score(folds[1 - h], rule, th[h]) for h in (0, 1)])     # tuned on h, tested on the other
        g = d.groupby("n")[["n_ok", "n_err", "recall", "precision"]].mean()
        g.loc["mean 2-5"] = g.mean()
        print(f"\nHELD-OUT groups, N from {rule}" + (f" (thresholds {th})" if th[0] is not None else ""))
        print(g.round(3).to_string())
        out[rule] = dict(threshold=th, table=g.round(4).to_dict())
    ref = []
    for sp in folds[0] + folds[1]:
        top = set(np.argsort(-sp["votes"])[:sp["n"]].tolist())
        ref.append(dict(scene=sp["scene"], n=sp["n"], recall=len(sp["true"] & top) / max(len(sp["true"]), 1)))
    g = pd.DataFrame(ref).groupby(["n", "scene"]).recall.mean().groupby("n").mean()
    print("\nreference, TRUE N given: recall by N " + " ".join(f"{v:.3f}" for v in g.values) + f"  mean {g.mean():.3f}")
    out["true N recall"] = g.round(4).to_dict()
    json.dump(out, open(paths.RESULTS / "mp_count_evidence.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
