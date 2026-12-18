"""Test-time ideas that need no training (CPU): longer evidence spans, unknown N, a wrong-set
control, a 10-person gallery, and how accurate set-constrained pseudo-labels would be.

Tracks are named one-to-one inside 30 s chunks (tracks alive together must differ). A span of
several chunks then ACCUMULATES those names (votes weighted by windows) and reports the most
voted identities.

python mp_inference.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from mp_error_analysis import CHUNK_S, MIN_CHUNK_WINDOWS, window_logp

SPANS = {"30 s": 1, "60 s": 2, "120 s": 4, "whole recording": 10 ** 9}
GALLERY = 10
DRAWS = 10


def assign(units, lp, cols):
    """one-to-one naming of the units using only the identities in `cols`; returns (ids, mean log-probs)."""
    C = np.stack([lp[u][:, cols].mean(0) for u in units])
    ri, ci = linear_sum_assignment(-C)
    return {int(i): int(cols[j]) for i, j in zip(ri, ci)}, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="repeat to ensemble")
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--scenes", choices=["all", "odd"], default="all",
                    help="odd = only the scenes never used for pseudo-labels (mp_pseudo.py)")
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_inference.json"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = M.load(a.tracks); F = M.Frames(T, dev)
    band = torch.load(a.model[0], map_location="cpu")["band"]
    use = (T["trk_band"] == band) & (T["trk_kind"] > 0)
    if a.scenes == "odd":
        use &= T["trk_scene"] % 2 == 1
    win = M.build_windows(T, np.where(use)[0])
    lps = []
    for m in a.model:
        lp, classes, _ = window_logp(m, T, F, win, dev)
        lps.append(lp)
    lp = np.mean(lps, 0)
    cidx = {c: i for i, c in enumerate(classes)}
    ncls = len(classes)
    everyone = np.arange(ncls)
    wtrue = M.window_labels(T, win, true_frames=True)
    scene = T["trk_scene"][win[:, 0]]
    wt = T["t"][win[:, 1]]
    t0 = {s: wt[scene == s].min() for s in np.unique(scene)}
    chunk = np.array([int((t - t0[s]) // CHUNK_S) for t, s in zip(wt, scene)])

    # ---- per chunk: the units (tracks) and the estimated number of people ----------
    scenes = {}
    for s in np.unique(scene):
        ws = np.where(scene == s)[0]
        kind, n = int(T["scene_kind"][s]), int(T["scene_n"][s])
        known = sorted(cidx[int(v)] for v in T["scene_ids"][s].split("_") if int(v) in cidx)
        chunks = []
        for c in np.unique(chunk[ws]):
            wc = ws[chunk[ws] == c]
            if len(wc) < MIN_CHUNK_WINDOWS:
                continue
            tracks = [wc[win[wc, 0] == k] for k in np.unique(win[wc, 0])]
            tracks.sort(key=len, reverse=True)
            alive = pd.Series(win[wc, 0]).groupby(np.round(wt[wc]).astype(int)).nunique()
            chunks.append(dict(tracks=tracks, n_hat=int(np.clip(round(alive.median()), 1, 5))))
        if chunks and known:
            scenes[int(s)] = dict(kind=kind, n=n, known=known, chunks=chunks)

    by_n = {}
    for s, d in scenes.items():
        by_n.setdefault((d["kind"], d["n"]), []).append(s)

    # ---- spans, unknown N, wrong-set control, gallery ------------------------------
    rng = np.random.default_rng(0)
    rows = []
    for s, d in scenes.items():
        true = set(d["known"])
        same_n = [x for x in by_n[(d["kind"], d["n"])] if x != s and set(scenes[x]["known"]) != true]   # another GROUP, not a re-recording of this one
        galleries = [np.concatenate([d["known"], rng.choice(np.setdiff1d(everyone, d["known"]),
                     GALLERY - len(true), replace=False)]).astype(int) for _ in range(DRAWS)]
        for gal_name, cols_list in (("48", [everyone]), ("10", galleries)):
            for nmode in ("true N", "estimated N"):
                votes = [np.zeros((len(d["chunks"]), ncls)) for _ in cols_list]
                nh = []
                for ci, c in enumerate(d["chunks"]):
                    k = d["n"] if nmode == "true N" else c["n_hat"]
                    nh.append(k)
                    units = c["tracks"][:k]
                    for g, cols in enumerate(cols_list):
                        ids, _ = assign(units, lp, cols)
                        for u, pid in ids.items():
                            votes[g][ci, pid] += len(units[u])
                for span, L in SPANS.items():
                    if gal_name == "10" and nmode == "estimated N":
                        continue
                    for a0 in range(0, len(d["chunks"]), L):
                        k = int(round(np.median(nh[a0:a0 + L])))
                        rec, prec, wrong = [], [], []
                        for v in votes:
                            tot = v[a0:a0 + L].sum(0)
                            top = [int(i) for i in np.argsort(-tot)[:k] if tot[i] > 0]
                            hit = len(true & set(top))
                            rec.append(hit / len(true)); prec.append(hit / max(len(top), 1))
                            if same_n and gal_name == "48":   # same predictions, another scene's people
                                other = set(scenes[same_n[rng.integers(len(same_n))]]["known"])
                                wrong.append(len(other & set(top)) / max(len(other), 1))
                        rows.append(dict(scene=s, kind=d["kind"], n=d["n"], gallery=gal_name, nmode=nmode, span=span,
                                         recall=np.mean(rec), precision=np.mean(prec),
                                         wrong=np.mean(wrong) if wrong else np.nan,
                                         n_err=abs(k - d["n"]), n_ok=float(k == d["n"])))
    df = pd.DataFrame(rows)
    # mean per scene first, so long recordings do not dominate
    per = df.groupby(["kind", "n", "gallery", "nmode", "span", "scene"])[["recall", "precision", "wrong", "n_ok"]].mean()
    res = {}

    def table(kind, gallery, nmode, col):
        g = per.loc[kind].reset_index()
        g = g[(g.gallery == gallery) & (g.nmode == nmode)]
        t = g.pivot_table(index="span", columns="n", values=col, aggfunc="mean").loc[list(SPANS)]
        t["mean 2-5"] = t[[c for c in t.columns if c >= 2]].mean(1)
        return t

    print(f"{band}: {len(a.model)} model(s), {len(scenes)} scenes, {ncls} identities")
    for kind, name in ((2, "REAL"), (1, "COMPOSITE")):
        for gallery, nmode, col, title in (("48", "true N", "recall", "set recall, 48 identities, true N"),
                                           ("48", "true N", "wrong", "WRONG-SET control (another scene's people)"),
                                           ("48", "estimated N", "recall", "set recall, N estimated from tracks"),
                                           ("48", "estimated N", "precision", "precision, N estimated"),
                                           ("10", "true N", "recall", "set recall, 10-person gallery (chance N/10)")):
            t = table(kind, gallery, nmode, col)
            print(f"\n{name}: {title}"); print(t.round(3).to_string())
            res[f"{name}|{title}"] = t.round(4).to_dict()
        t = table(kind, "48", "estimated N", "n_ok")
        print(f"\n{name}: share of spans where estimated N equals true N"); print(t.round(3).to_string())
        res[f"{name}|n_estimate_correct"] = t.round(4).to_dict()

    # ---- pseudo-labels: name tracks using only the people known to be present ------
    pl = []
    for s, d in scenes.items():
        if d["n"] < 2:
            continue
        cols = np.array(d["known"])
        for c in d["chunks"]:
            units = c["tracks"][:len(cols)]
            ids, C = assign(units, lp, cols)
            for u, pid in ids.items():
                col = list(cols).index(pid)
                rest = np.delete(C[u], col)
                margin = float(C[u][col] - rest.max()) if len(rest) else 0.0
                r = dict(kind=d["kind"], margin=margin, n_win=len(units[u]))
                if d["kind"] == 1:
                    v, ct = np.unique(wtrue[units[u]], return_counts=True)
                    r["ok"] = bool(classes[pid] == int(v[ct.argmax()]))
                    r["chance"] = 1 / len(cols)
                pl.append(r)
    pl = pd.DataFrame(pl)
    comp, real = pl[pl.kind == 1], pl[pl.kind == 2]
    print("\nPSEUDO-LABELS (names restricted to the people present; accuracy measured on composites)")
    res["pseudo"] = []
    for keep in (1.0, 0.75, 0.5, 0.25):
        thr = comp.margin.quantile(1 - keep) if keep < 1 else -np.inf
        cs, rs = comp[comp.margin >= thr], real[real.margin >= thr]
        row = dict(keep_most_confident=keep, composite_accuracy=float(cs.ok.astype(float).mean()),
                   composite_chance=float(cs.chance.astype(float).mean()), real_tracks=int(len(rs)),
                   real_windows=int(rs.n_win.sum()))
        res["pseudo"].append(row); print("  " + json.dumps({k: round(v, 3) for k, v in row.items()}))
    json.dump(dict(models=[os.path.basename(m) for m in a.model], band=band, **res), open(a.out, "w"),
              indent=1, default=float)
    print("->", a.out)


if __name__ == "__main__":
    main()
