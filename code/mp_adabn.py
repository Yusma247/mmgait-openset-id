"""Test-time BatchNorm re-estimation (AdaBN) on CPU: no labels, no training, no gradient.

Every BatchNorm layer keeps the feature means/variances of the TRAINING data. In a new room or session those
statistics shift. AdaBN (Li et al., 2016/2018) re-estimates them on unlabeled windows of the new domain; a
partial version mixes source and target statistics (Schneider et al., NeurIPS 2020: alpha * target +
(1 - alpha) * source). Backprop-free BN-statistics updates remain a competitive test-time adaptation baseline
for point clouds (e.g. SMART-PC, 2025).

A. Cross-room (models trained with --hold-room, results/run_mp_xroom/): the 7 people's recordings in the held-out
   room. Target statistics from (i) every solo window in that room, any person, unlabeled ("room"), or (ii) the
   test windows themselves ("transductive"). Window and track accuracy, 48 identities (chance 0.02).
B. Group scenes (any model): target statistics from the real group windows of that band; set recall with true
   N (same scoring as mp_quality_vote.py / mp_inference.py).

python mp_adabn.py --xroom ../results/run_mp_xroom/*.pt --group ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, copy, json, os

import numpy as np
import torch

import mp_data as M
import paths
from mp_core import SCALE, load_model
from mp_quality_vote import scene_recall
from mp_xroom_tracks import held_out

ALPHAS = (0.5, 1.0)


def logp(net, W, F, win, variant):
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            zs.append(net(M.prepare(x, c, variant, train=False)).numpy())
    cos = np.concatenate(zs) @ W.T
    return (SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))).astype(np.float32)


def adapt(net, F, win, variant, alpha):
    """copy of net with BN running stats = alpha * stats(win) + (1 - alpha) * training stats"""
    new = copy.deepcopy(net)
    bns = [m for m in new.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    src = [(m.running_mean.clone(), m.running_var.clone()) for m in bns]
    for m in bns:
        m.reset_running_stats(); m.momentum = None             # cumulative average over all target batches
    new.eval()                                                # dropout etc. off ...
    for m in bns:                                             # ... and only the BN layers collect statistics
        m.train()
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            new(M.prepare(x, c, variant, train=False))
    assert all(int(m.num_batches_tracked) > 0 for m in bns), "BN statistics were not updated"
    for m, (mu, var) in zip(bns, src):
        m.running_mean.mul_(alpha).add_((1 - alpha) * mu)
        m.running_var.mul_(alpha).add_((1 - alpha) * var)
    return new.eval()


def acc_window_track(lp, classes, win, y):
    cl = np.array(classes)
    w = float((cl[lp.argmax(1)] == y).mean())
    tr = [cl[lp[win[:, 0] == k].mean(0).argmax()] == y[win[:, 0] == k][0]
          for k in np.unique(win[:, 0]) if (win[:, 0] == k).sum() >= 3]
    return w, float(np.mean(tr)), len(tr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xroom", nargs="*", default=[])
    ap.add_argument("--group", nargs="*", default=[])
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_adabn.json"))
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    T = M.load(a.tracks); F = M.Frames(T, torch.device("cpu"))
    rm = np.array([str(x) for x in T["scene_room"]])[T["trk_scene"]]
    res = {"xroom": [], "group": []}

    for m in sorted(a.xroom):
        net, W, classes, ck = load_model(m)
        room = json.load(open(m[:-3] + ".json"))["args"]["hold_room"]
        cross, _ = held_out(T, ck["band"], room, classes)
        win = M.build_windows(T, cross)
        y = T["trk_label"][win[:, 0]]
        room_solo = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] == 0) & (rm == room))[0]
        w_room = M.build_windows(T, room_solo)
        print(f"\n{os.path.basename(m)}: held-out {room}, {len(win)} test windows; "
              f"{len(w_room)} unlabeled {room} solo windows for statistics", flush=True)
        cross_set, shared = set(cross.tolist()), set(_)
        # controls: (a) the held-out room WITHOUT the 7 test people (pure room calibration);
        # (b) clean, un-augmented windows of the TRAINING data (other room) = re-calibration only ("precise BN")
        others = room_solo[~np.isin(T["trk_label"][room_solo], sorted(shared))]
        w_others = M.build_windows(T, others)
        tr_clean = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] == 0) & (rm != room)
                            & (T["trk_split"] == 0))[0]
        w_clean = M.build_windows(T, tr_clean)[::4]
        same = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] == 0) & (rm != room)
                        & (T["trk_split"] == 1))[0]
        w_same = M.build_windows(T, same)
        y_same = T["trk_label"][w_same[:, 0]]
        r = dict(model=os.path.basename(m))
        r["none"] = acc_window_track(logp(net, W, F, win, ck["variant"]), classes, win, y)
        r["same-room val, none"] = acc_window_track(logp(net, W, F, w_same, ck["variant"]), classes, w_same, y_same)
        for name, wsrc in (("room, other people", w_others), ("clean training data", w_clean)):
            ad = adapt(net, F, wsrc, ck["variant"], 1.0)
            r[f"{name} a=1.0"] = acc_window_track(logp(ad, W, F, win, ck["variant"]), classes, win, y)
            r[f"same-room val, {name}"] = acc_window_track(logp(ad, W, F, w_same, ck["variant"]), classes, w_same,
                                                           y_same)
        del cross_set
        for al in ALPHAS:
            r[f"room a={al}"] = acc_window_track(logp(adapt(net, F, w_room, ck["variant"], al), W, F, win,
                                                     ck["variant"]), classes, win, y)
            r[f"transductive a={al}"] = acc_window_track(logp(adapt(net, F, win, ck["variant"], al), W, F, win,
                                                             ck["variant"]), classes, win, y)
        for k, v in r.items():
            if k != "model":
                print(f"   {k:20s} window {v[0]:.3f}   track {v[1]:.3f} ({v[2]} tracks)")
        res["xroom"].append(r)

    for m in a.group:
        net, W, classes, ck = load_model(m)
        win = M.build_windows(T, np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] > 0))[0])
        real = win[T["trk_kind"][win[:, 0]] == 2]
        print(f"\n{os.path.basename(m)}: group scenes, statistics from {len(real)} real group windows", flush=True)
        out = {}
        for name, mdl in [("none", net)] + [(f"group a={al}", adapt(net, F, real, ck["variant"], al)) for al in ALPHAS]:
            df = scene_recall(T, win, logp(mdl, W, F, win, ck["variant"]), classes, {"uniform": np.ones(len(win))})
            df = df[(df.n >= 2)]
            g = df.groupby(["kind", "span", "n"]).recall.mean().groupby(["kind", "span"]).mean()
            out[name] = {f"{'REAL' if k == 2 else 'COMPOSITE'} {s}": round(float(v), 4) for (k, s), v in g.items()}
        keys = [k for k in out["none"] if not (k.startswith("COMPOSITE") and k.split(" ", 1)[1] in ("120 s", "whole recording"))]
        print(f"   {'':16s}" + "".join(f"{k:>22s}" for k in keys))
        for name, d in out.items():
            print(f"   {name:16s}" + "".join(f"{d[k]:22.3f}" for k in keys))
        res["group"].append(dict(model=os.path.basename(m), **out))
    json.dump(res, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
