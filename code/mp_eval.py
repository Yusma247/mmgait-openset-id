"""Evaluate a trained identity model (mp_train.py) on tracked multi-person scenes.

For every composite (exact labels) and real (set labels) scene of the model's band,
computes all evaluation modes at once, so ladder steps 4/6/7 need no retraining:
  window   each window's own top-1 identity (no help from tracking)
  track    one identity per track = argmax of its mean window probability
           (two tracks may get the same person)
  assign   ladder 4: one-to-one assignment of identities to tracks per scene
           (Hungarian on mean log-probabilities; Pegoraro & Rossi 2021)
  +repair  ladder 6: split a track where its smoothed identity changes for
           >= REPAIR_WINDOWS consecutive windows (a swap after paths crossed)
  +skip    ladder 7: drop windows with > 30% frames from split clusters
Scenes are scored in 30 s chunks (recordings last minutes and tracks break and
restart); within a chunk only the N tracks with most windows are used (as many
guesses as people).

Metrics per chunk:
  set_hit     |predicted ids ∩ true ids| / (#true ids the model knows)   (real + composite)
  win_hit     share of windows whose identity is in the scene's true set (real + composite)
  win_acc     share of windows whose identity equals the window's true person (composite)
Chance level for set_hit / win_hit ~ N / #classes.

Writes results/runs_mp/eval_<tracker>_<band>_v<variant>_s<seed>.json
"""
import argparse, json, os

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from model import build_net

REPAIR_WINDOWS = 3
EMA = 0.7
SHARED_MAX = 0.3
SCALE = 16.0
GALLERY = 10          # paper-comparable setting: pick among 10 people, the true ones plus random others
GALLERY_DRAWS = 20
CHUNK_S = 30.0
MIN_CHUNK_WINDOWS = 3


def scene_modes(track_ids, win, logp, T, true_set, mode_flags, n):
    """Returns per-window predicted id (via its track's assignment) for one scene."""
    repair, skip = mode_flags
    keep = np.ones(len(win), bool)
    if skip:
        sh = T["shared"][win[:, 1:2] + np.arange(M.NSTEPS)[None]].mean(1)
        keep = sh <= SHARED_MAX
    # sub-tracks
    units = []          # (window indices)
    for k in track_ids:
        w = np.where((win[:, 0] == k) & keep)[0]
        if len(w) == 0:
            continue
        if not repair:
            units.append(w); continue
        s = np.exp(logp[w[0]]); cur = s.argmax(); start = 0; run = 0; cand = None
        for i in range(1, len(w)):
            s = EMA * s + (1 - EMA) * np.exp(logp[w[i]])
            a = s.argmax()
            if a != cur:
                run = run + 1 if a == cand else 1
                cand = a
                if run >= REPAIR_WINDOWS:
                    cut = i - run + 1
                    units.append(w[start:cut]); start = cut; cur = a; run = 0
            else:
                run = 0
        units.append(w[start:])
    units = sorted(units, key=len, reverse=True)[:n]
    return units


def gallery_hit(C, known_idx, n_classes, one_to_one, rng, size=GALLERY, draws=GALLERY_DRAWS):
    """Set recall when the model only chooses among `size` people: the scene's true (known) people
    plus random others. C: (units, classes) mean log-probabilities. Averaged over random galleries.
    Chance = len(known)/size. one_to_one: Hungarian over the gallery, else per-track argmax."""
    known_idx = np.array(sorted(known_idx))
    if len(known_idx) == 0 or len(C) == 0 or len(known_idx) > size:
        return np.nan
    others = np.setdiff1d(np.arange(n_classes), known_idx)
    hits = []
    for _ in range(draws):
        gal = np.concatenate([known_idx, rng.choice(others, size - len(known_idx), replace=False)])
        sub = C[:, gal]
        if one_to_one:
            ri, ci = linear_sum_assignment(-sub)
            pick = {gal[j] for j in ci}
        else:
            pick = {gal[j] for j in sub.argmax(1)}
        hits.append(len(pick & set(known_idx.tolist())) / len(known_idx))
    return float(np.mean(hits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--tracker", default=None, help="label for the output file (default from --tracks)")
    ap.add_argument("--out", default=str(paths.RUNS_MP))
    a = ap.parse_args()
    tracker = a.tracker or os.path.basename(a.tracks).replace("prepared_pg_tracks_", "").replace(".npz", "")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location="cpu")
    arch = ck.get("arch", "pointnet-tcn")
    net = build_net(arch, emb_dim=ck["emb"], cin=ck["cin"]); net.load_state_dict(ck["net"]); net.to(dev).eval()
    W = torch.nn.functional.normalize(ck["W"], dim=1).numpy()
    classes = list(ck["classes"]); cidx = {c: i for i, c in enumerate(classes)}

    T = M.load(a.tracks)
    F = M.Frames(T, dev)
    sel = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] > 0))[0]
    win = M.build_windows(T, sel)
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            zs.append(net(M.prepare(x, c, ck["variant"], train=False)).cpu().numpy())
    z = np.concatenate(zs)
    cos = z @ W.T
    logp = SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))
    top1 = np.array(classes)[cos.argmax(1)]
    wtrue = M.window_labels(T, win, true_frames=True)     # -1 for real scenes
    wscene = T["trk_scene"][win[:, 0]]
    # evaluation unit = 30 s chunk of a scene (recordings last minutes and tracks
    # break and restart, so one-to-one assignment only makes sense among tracks
    # alive at the same time)
    wt = T["t"][win[:, 1]]
    t0 = {s_: wt[wscene == s_].min() for s_ in np.unique(wscene)}
    wchunk = np.array([int((t - t0[s_]) // CHUNK_S) for t, s_ in zip(wt, wscene)])
    unit_key = wscene.astype(np.int64) * 10000 + wchunk

    modes = {"window": None, "track": None, "assign": (False, False), "assign+repair": (True, False),
             "assign+skip": (False, True), "assign+repair+skip": (True, True)}
    rows = []
    for key in np.unique(unit_key):
        ws = np.where(unit_key == key)[0]
        if len(ws) < MIN_CHUNK_WINDOWS:
            continue
        s = int(key // 10000)
        kind, n = int(T["scene_kind"][s]), int(T["scene_n"][s])
        true_set = set(int(v) for v in T["scene_ids"][s].split("_"))
        known = true_set & set(classes)
        base = dict(scene=int(s), chunk=int(key % 10000), kind=kind, n=n, route=str(T["scene_route"][s]),
                    room=str(T["scene_room"][s]), n_known=len(known), n_tracks=int(len(np.unique(win[ws, 0]))))
        for mode, flags in modes.items():
            r = dict(base, mode=mode)
            if mode == "window":
                pred = top1[ws]
                r["set_hit"] = np.nan          # no track-level guesses in this mode
            else:
                tracks = np.unique(win[ws, 0])
                lp = logp[ws]
                if mode == "track":
                    units = sorted([np.where(win[ws, 0] == k)[0] for k in tracks], key=len, reverse=True)[:n]
                    ids = [classes[int(lp[u].mean(0).argmax())] for u in units]
                    C = np.stack([lp[u].mean(0) for u in units]) if units else np.zeros((0, len(classes)))
                else:
                    units = scene_modes(tracks, win[ws], lp, T, true_set, flags, n)
                    if units:
                        C = np.stack([lp[u].mean(0) for u in units])
                        ri, ci = linear_sum_assignment(-C)
                        ids = [None] * len(units)
                        for i_, j_ in zip(ri, ci):
                            ids[i_] = classes[j_]
                    else:
                        ids = []
                        C = np.zeros((0, len(classes)))
                pred = np.full(len(ws), -2)
                for u, pid in zip(units, ids):
                    pred[u] = pid
                r["set_hit"] = len(known & set(ids)) / max(len(known), 1) if known else np.nan
                r["coverage"] = float((pred != -2).mean())
                kidx = [cidx[c] for c in known]
                r["set_hit_g10"] = gallery_hit(C, kidx, len(classes), mode != "track",
                                               np.random.default_rng(int(key) % (2 ** 31)))
                r["chance_g10"] = len(known) / GALLERY
            used = pred != -2
            r["win_hit"] = float(np.isin(pred[used], list(true_set)).mean()) if used.any() else np.nan
            if kind == 1:
                r["win_acc"] = float((pred[used] == wtrue[ws][used]).mean()) if used.any() else np.nan
            rows.append(r)

    out = os.path.join(a.out, f"eval_{tracker}_{ck['band']}_v{ck['variant']}_s{ck['seed']}"
                       + ("" if arch == "pointnet-tcn" else f"_{arch}") + ".json")
    json.dump(dict(model=os.path.basename(a.model), tracker=tracker, band=ck["band"], variant=ck["variant"],
                   seed=ck["seed"], arch=arch, n_classes=len(classes), rows=rows), open(out, "w"), indent=0, default=float)
    # short summary
    import pandas as pd
    df = pd.DataFrame(rows)
    print(df.groupby(["kind", "n", "mode"])[["set_hit", "set_hit_g10", "chance_g10", "win_hit", "win_acc"]].mean().round(3).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
