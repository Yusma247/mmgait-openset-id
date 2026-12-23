"""Do tracker gaps cost accuracy, and does filling them in time help? (CPU, one trained model, no training)

In the real group recordings a track often misses frames (77 GHz: 54% of 30-frame windows contain a gap, 1.9 gaps
per window; solo training windows: 7%, 0.08). A window is 30 STORED frames, so a gap squeezes more than 3 s of
walking into 30 steps and breaks the gait rhythm.

Test on clean solo validation windows (exact labels): copy the missed-frame pattern of a randomly drawn real group
window of the same radar onto each solo window, and score
  clean         the window as recorded
  gaps          the frames the group pattern says the tracker missed are removed (what group windows look like)
  gaps, filled  the same missing frames, but every 0.1 s slot is filled with the last seen frame, so the window
                again covers 3 s at the true pace (a possible inference/training fix)
  sparse        each frame keeps a random subset of its points, as many as the matching frame of a real group
                window has (never more than it had): group density, frame by frame
  sparse + gaps both
Reference: window accuracy of the labelled composite crowd tracks (tracker output, no occlusion).
Same windows, same patterns in every condition; window accuracy over 48 identities and the mean log-probability
of the true person.

python mp_gap_test.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json

import numpy as np
import torch

import mp_data as M
import paths
from mp_core import SCALE, load_model


def group_patterns(T, band):
    """missed frames between consecutive stored frames, for every real group window of the band (W, 29)"""
    tracks = np.where((T["trk_band"] == band) & (T["trk_kind"] == 2))[0]
    win = M.build_windows(T, tracks)
    t = T["t"]
    d = t[win[:, 1][:, None] + np.arange(1, M.NSTEPS)] - t[win[:, 1][:, None] + np.arange(M.NSTEPS - 1)]
    cnt = T["cnt"][win[:, 1][:, None] + np.arange(M.NSTEPS)].astype(np.int64)
    return np.clip(np.round(d / 0.1).astype(int) - 1, 0, None), cnt


def score(net, W, ck, X, C, idx, y, target=None):
    acc, lpt = [], []
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for i in range(0, len(idx), 512):
            j = torch.as_tensor(idx[i:i + 512])
            x, c = X[j].float(), C[j]
            if target is not None:                       # random subset of each frame's points, group-sized
                N = x.shape[2]
                valid = torch.arange(N)[None, None] < c[..., None]
                order = (torch.rand(valid.shape, generator=g) + (~valid).float() * 2).argsort(-1)
                x = x.gather(2, order[..., None].expand_as(x))
                c = torch.minimum(c, torch.as_tensor(target[i:i + 512])).clamp(min=1)
            z = torch.nn.functional.normalize(net(M.prepare(x, c, ck["variant"], train=False)), dim=1).numpy()
            cos = z @ W.T
            lp = SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))
            acc.append(lp.argmax(1) == y[i:i + 512]); lpt.append(lp[np.arange(len(lp)), y[i:i + 512]])
    return float(np.concatenate(acc).mean()), float(np.concatenate(lpt).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    a = ap.parse_args()
    net, W, classes, ck = load_model(a.model)
    band = ck["band"]
    T = M.load(a.tracks)
    X = torch.from_numpy(T["X"]); C = torch.from_numpy(T["cnt"].astype(np.int64))
    cidx = {c: i for i, c in enumerate(classes)}
    pat, gcnt = group_patterns(T, band)
    has_gap = pat.sum(1) > 0
    print(f"{band}: {len(pat)} real group windows, {has_gap.mean():.2f} with a gap; missed frames per window "
          f"mean {pat.sum(1).mean():.2f}, among gapped windows {pat[has_gap].sum(1).mean():.2f}", flush=True)

    off = T["trk_off"]
    va = np.where((T["trk_band"] == band) & (T["trk_kind"] == 0) & (T["trk_split"] == 1))[0]
    rng = np.random.default_rng(0)
    rows = {k: [] for k in ("clean", "gaps", "filled", "y", "gapped", "tcnt")}
    for k in va:
        a0, b0 = int(off[k]), int(off[k + 1])
        y = cidx.get(int(T["trk_label"][k]))
        if y is None:
            continue
        tt = T["t"][a0:b0]
        for s in range(a0, b0 - M.NSTEPS + 1, M.STEP):
            if T["t"][s + M.NSTEPS - 1] - T["t"][s] > 0.1 * M.NSTEPS * 1.05:     # clean windows only
                continue
            r = rng.integers(len(pat)); p = pat[r]
            stored = s + np.concatenate([[0], np.cumsum(1 + p)])                  # frames a gappy track keeps
            if stored[-1] >= b0:
                continue
            seen = np.zeros(stored[-1] - s + 1, bool); seen[stored - s] = True
            last = np.maximum.accumulate(np.where(seen, np.arange(len(seen)), 0)) + s
            rows["clean"].append(s + np.arange(M.NSTEPS))
            rows["gaps"].append(stored)
            rows["filled"].append(last[:M.NSTEPS])                                 # 3 s at the true pace
            rows["y"].append(y); rows["gapped"].append(p.sum() > 0); rows["tcnt"].append(gcnt[r])
    y = np.array(rows["y"]); g = np.array(rows["gapped"]); tc = np.stack(rows["tcnt"])
    print(f"{len(y)} clean solo validation windows, {g.mean():.2f} given a gap pattern", flush=True)
    res = {}
    for cond, src, sparse in (("clean", "clean", False), ("gaps", "gaps", False), ("filled", "filled", False),
                              ("sparse", "clean", True), ("sparse+gaps", "gaps", True)):
        idx = np.stack(rows[src])
        res[cond] = {}
        for name, m in (("all windows", np.ones(len(y), bool)), ("windows given a gap", g)):
            acc, lpt = score(net, W, ck, X, C, idx[m], y[m], tc[m] if sparse else None)
            res[cond][name] = dict(acc=acc, logp_true=lpt, n=int(m.sum()))
        print(f"  {cond:11s} all: acc {res[cond]['all windows']['acc']:.3f}  |  given a gap: acc "
              f"{res[cond]['windows given a gap']['acc']:.3f}, log p(true) {res[cond]['windows given a gap']['logp_true']:.2f}",
              flush=True)
    from mp_core import window_logp                       # reference: labelled composite crowd tracks
    ct = np.where((T["trk_band"] == band) & (T["trk_kind"] > 0))[0]
    cw = M.build_windows(T, ct)
    lp, _, _ = window_logp(a.model, T, M.Frames(T, "cpu"), cw)
    comp = T["trk_kind"][cw[:, 0]] == 1
    yl = np.array([cidx.get(int(v), -1) for v in T["trk_label"][cw[comp, 0]]])
    res["composite crowd tracks"] = {}
    for n in (1, 2, 3, 4, 5):
        m = T["scene_n"][T["trk_scene"][cw[comp, 0]]] == n
        res["composite crowd tracks"][f"N={n}"] = float((lp[comp][m].argmax(1) == yl[m]).mean())
    print("  composite crowd tracks, window acc by N:", {k: round(v, 3) for k, v in res["composite crowd tracks"].items()})
    json.dump(dict(model=a.model, band=band, gap_share=float(has_gap.mean()), **res),
              open(paths.RESULTS / f"mp_gap_test_{band}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
