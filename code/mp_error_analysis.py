"""Where do multi-person identity errors come from, and does smarter averaging help? (CPU, no training)

Uses the per-frame truth stored in the tracked composite scenes (true id, purity of the cluster,
shared flag, points per frame) to answer:
  A. window accuracy by crowding (cluster purity, shared-cluster share, points per frame, N people)
  B. track errors: were the wrong tracks mixed (tracker error) or clean (network error)?
  C. test-time aggregation: mean log-prob vs point-weighted vs dropping sparse windows vs median ...
     scored on composites (per-track accuracy, set hit) and real scenes (set hit)
Several --model files are ensembled (log-probs averaged), so seed ensembling is the same call.

python mp_error_analysis.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt [--model other.pt ...]
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from model import build_net

SCALE = 16.0
CHUNK_S = 30.0
MIN_CHUNK_WINDOWS = 3


def window_logp(path, T, F, win, dev):
    ck = torch.load(path, map_location="cpu")
    net = build_net(ck.get("arch", "pointnet-tcn"), emb_dim=ck["emb"], cin=ck["cin"])
    net.load_state_dict(ck["net"]); net.to(dev).eval()
    W = torch.nn.functional.normalize(ck["W"], dim=1).numpy()
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            zs.append(net(M.prepare(x, c, ck["variant"], train=False)).cpu().numpy())
    cos = np.concatenate(zs) @ W.T
    return SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True)), list(ck["classes"]), ck


def aggregate(lp, cnt, how):
    """lp (windows, classes) log-probs of one track; cnt (windows,) mean points per frame."""
    if how == "mean":
        return lp.mean(0)
    if how == "prob":                       # average probabilities, not log-probs
        return np.log(np.exp(lp).mean(0) + 1e-12)
    if how == "median":
        return np.median(lp, 0)
    if how == "weighted":                   # windows with more points count more
        return (lp * cnt[:, None]).sum(0) / max(cnt.sum(), 1e-9)
    if how == "drop_sparse":                # ignore the sparsest third of the windows
        keep = cnt >= np.quantile(cnt, 0.33)
        return lp[keep].mean(0)
    if how == "confident":                  # keep the most confident 50% of windows
        conf = lp.max(1)
        keep = conf >= np.median(conf)
        return lp[keep].mean(0)
    raise ValueError(how)


HOWS = ["mean", "prob", "median", "weighted", "drop_sparse", "confident"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="repeat to ensemble")
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_error_analysis.json"))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = M.load(a.tracks); F = M.Frames(T, dev)
    ck0 = torch.load(a.model[0], map_location="cpu")
    band = ck0["band"]
    sel = np.where((T["trk_band"] == band) & (T["trk_kind"] > 0))[0]
    win = M.build_windows(T, sel)
    lps = []
    for m in a.model:
        lp, classes, ck = window_logp(m, T, F, win, dev)
        assert list(classes) == list(ck0["classes"])
        lps.append(lp)
    lp = np.mean(lps, 0)                                         # ensemble = mean log-prob
    cidx = {c: i for i, c in enumerate(classes)}
    print(f"{band}: {len(a.model)} model(s), {len(win)} windows, {len(classes)} classes")

    idx = win[:, 1:2] + np.arange(M.NSTEPS)[None]
    cnt = T["cnt"][idx].astype(float).mean(1)
    pur = T["purity"][idx].astype(float).mean(1)
    shr = T["shared"][idx].mean(1)
    wtrue = M.window_labels(T, win, true_frames=True)
    kind = T["trk_kind"][win[:, 0]]
    scene = T["trk_scene"][win[:, 0]]
    nppl = T["scene_n"][scene]
    pred = np.array(classes)[lp.argmax(1)]
    res = {}

    # ---- A: composite window accuracy by crowding -----------------------------------
    c = kind == 1
    df = pd.DataFrame(dict(ok=(pred == wtrue)[c], pur=pur[c], shr=shr[c], cnt=cnt[c], n=nppl[c]))
    print(f"\nA. composite window accuracy (all {c.sum()} windows): {df.ok.mean():.3f}")
    tab = {}
    for name, col, bins in (("cluster purity", "pur", [0, .7, .9, .99, 1.01]),
                            ("shared-cluster share", "shr", [-.01, 0, .3, .7, 1.01]),
                            ("points per frame", "cnt", [0, 8, 14, 20, 30, 65]),
                            ("people in scene", "n", [1, 2, 3, 4, 5, 6])):
        g = df.groupby(pd.cut(df[col], bins, right=False), observed=True).ok.agg(["mean", "size"])
        print(f"  by {name}:"); print("   " + g.round(3).to_string().replace("\n", "\n   "))
        tab[name] = {str(k): [round(float(v["mean"]), 3), int(v["size"])] for k, v in g.iterrows()}
    res["A_window_acc"] = tab

    # ---- B: track errors, clean vs mixed --------------------------------------------
    rows = []
    for k in np.unique(win[c, 0]):
        w = np.where((win[:, 0] == k))[0]
        if len(w) < MIN_CHUNK_WINDOWS:
            continue
        v, ct = np.unique(wtrue[w], return_counts=True)
        true_id = int(v[ct.argmax()])
        if true_id not in cidx:
            continue
        rows.append(dict(track=int(k), n_win=len(w), true_share=float(ct.max() / len(w)),
                         purity=float(pur[w].mean()), shared=float(shr[w].mean()),
                         ok=bool(np.array(classes)[aggregate(lp[w], cnt[w], "mean").argmax()] == true_id)))
    tr = pd.DataFrame(rows)
    tr["kind"] = np.where(tr.purity >= 0.9, "clean track (purity>=0.9)", "mixed track (purity<0.9)")
    g = tr.groupby("kind").ok.agg(["mean", "size"])
    wrong = tr[~tr.ok]
    print(f"\nB. composite tracks: {len(tr)}, correctly named {tr.ok.mean():.3f}")
    print("   " + g.round(3).to_string().replace("\n", "\n   "))
    print(f"   of the {len(wrong)} wrong tracks: {(wrong.purity < 0.9).mean():.2f} were mixed (tracker), "
          f"{(wrong.purity >= 0.9).mean():.2f} were clean (network)")
    res["B_tracks"] = dict(n=len(tr), acc=float(tr.ok.mean()),
                           by_kind={k: [round(float(v["mean"]), 3), int(v["size"])] for k, v in g.iterrows()},
                           wrong_mixed_share=float((wrong.purity < 0.9).mean()) if len(wrong) else None)

    # ---- C: aggregation variants ----------------------------------------------------
    wt = T["t"][win[:, 1]]
    t0 = {s_: wt[scene == s_].min() for s_ in np.unique(scene)}
    chunk = np.array([int((t - t0[s_]) // CHUNK_S) for t, s_ in zip(wt, scene)])
    ukey = scene.astype(np.int64) * 10000 + chunk
    out = []
    for key in np.unique(ukey):
        ws = np.where(ukey == key)[0]
        if len(ws) < MIN_CHUNK_WINDOWS:
            continue
        s = int(key // 10000); kd = int(T["scene_kind"][s]); n = int(T["scene_n"][s])
        true_set = {int(v) for v in T["scene_ids"][s].split("_")}
        known = true_set & set(classes)
        tracks = np.unique(win[ws, 0])
        units = sorted([ws[win[ws, 0] == t] for t in tracks], key=len, reverse=True)[:n]
        for how in HOWS:
            C = np.stack([aggregate(lp[u], cnt[u], how) for u in units])
            ri, ci = linear_sum_assignment(-C)
            ids = {classes[j] for j in ci}
            r = dict(kind=kd, n=n, how=how, set_hit=len(known & ids) / max(len(known), 1) if known else np.nan)
            if kd == 1:
                accs = []
                for i_, j_ in zip(ri, ci):
                    u = units[i_]; v, ct = np.unique(wtrue[u], return_counts=True)
                    accs.append(classes[j_] == int(v[ct.argmax()]))
                r["track_acc"] = float(np.mean(accs))
            out.append(r)
    d = pd.DataFrame(out)
    print("\nC. aggregation of a track's windows (one-to-one assignment per 30 s chunk)")
    for kd, name in ((1, "composite"), (2, "real")):
        g = d[d.kind == kd].pivot_table(index="how", columns="n", values="set_hit", aggfunc="mean").loc[HOWS]
        g["mean"] = g.mean(1)
        print(f"  {name} set_hit by N:"); print("   " + g.round(3).to_string().replace("\n", "\n   "))
        res[f"C_{name}_set_hit"] = g.round(4).to_dict()
    g = d[d.kind == 1].groupby("how").track_acc.mean().loc[HOWS]
    print("  composite per-track accuracy:"); print("   " + g.round(3).to_string().replace("\n", "\n   "))
    res["C_comp_track_acc"] = g.round(4).to_dict()
    json.dump(dict(models=[os.path.basename(m) for m in a.model], band=band, **res), open(a.out, "w"), indent=1, default=float)
    print("->", a.out)


if __name__ == "__main__":
    main()
