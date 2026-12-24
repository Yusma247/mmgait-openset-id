"""One person on a NEW walk: can test-time fixes recover accuracy on a recording the network never saw? No training
(GPU if available, else CPU).

Models trained with --hold-route (notebook 9e/9f) never saw the held-out route's recordings; the test set is the
same as mp_solo_eval.py (people who walked both routes, all their held-out-route walking). For an ordinary model
the test set is the last 15% of each solo recording (same walk), as a reference.

Conditions, each scored at 3 s / 10 s / 30 s / 60 s (blocks of consecutive windows inside one recording):
  none                 the model as trained
  intensity off        intensity channel set to its frame mean (0 after centring) at test time. If intensity is a
                       session cue (Pegoraro & Rossi 2021: multi-day training learns to ignore received power), it
                       hurts the same walk more than the new walk.
  BN other people      BatchNorm statistics re-estimated on the held-out-route walks of the OTHER half of the
                       people (halves alternate by id, both directions), then the scored half is tested. No label
                       and no walk of a scored person is used (the leak-free control from the cross-room test).
  BN first half        BatchNorm statistics from the first half (in time) of every held-out recording, all
                       people, unlabeled; scored on the second half. "none, second half" is its baseline.
alpha 1.0 = only new-walk statistics, 0.5 = mixed with the training statistics (Schneider et al. 2020).

python mp_newwalk.py --models ../results/runs_mp_loss/model_77Ghz_radar_v4_s0_hold-free_cosface.pt ...
"""
import argparse, json, os

import numpy as np
import torch

import mp_data as M
import paths
from mp_adabn import adapt
from mp_core import SCALE, load_model

SPANS = {"3 s": 1, "10 s": 8, "30 s": 28, "60 s": 58}
INTENSITY = 4                       # channel index of log-intensity in mp_data.prepare's output


def test_tracks(T, ck):
    k_all = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] == 0))[0]
    if not ck.get("hold_route"):
        return k_all[T["trk_split"][k_all] == 1]
    rt = np.array([str(x) for x in T["scene_route"]])[T["trk_scene"][k_all]]
    lab = T["trk_label"][k_all]
    both = set(lab[rt == ck["hold_route"]].tolist()) & set(lab[rt != ck["hold_route"]].tolist())
    return k_all[(rt == ck["hold_route"]) & np.isin(lab, sorted(both))]


def logp(net, W, F, win, variant, intensity=True):
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            f = M.prepare(x, c, variant, train=False)
            if not intensity:
                f = f.clone(); f[..., INTENSITY] = 0
            zs.append(torch.nn.functional.normalize(net(f), dim=1).cpu().numpy())
    cos = np.concatenate(zs) @ W.T
    return (SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))).astype(np.float32)


def spans(lp, y, T, win, m):
    """accuracy per span over windows m (bool), blocks of consecutive windows inside one recording"""
    rec = T["trk_scene"][win[:, 0]]
    out = {}
    for name, L in SPANS.items():
        hits = []
        for r in np.unique(rec[m]):
            idx = np.where((rec == r) & m)[0]
            idx = idx[np.argsort(T["t"][win[idx, 1]], kind="stable")]
            for s in range(0, len(idx) - L + 1, L):
                b = idx[s:s + L]
                hits.append(lp[b].mean(0).argmax() == y[b[0]])
        out[name] = (float(np.mean(hits)), len(hits)) if hits else (None, 0)
    return out


def run(path, T, F, dev):
    net, W, classes, ck = load_model(path, dev)
    v = int(ck["variant"])
    cidx = {c: i for i, c in enumerate(classes)}
    win = M.build_windows(T, test_tracks(T, ck))
    y = np.array([cidx.get(int(T["trk_label"][k]), -1) for k in win[:, 0]])
    win, y = win[y >= 0], y[y >= 0]
    allw = np.ones(len(win), bool)
    res = {"model": os.path.basename(path), "variant": v, "test": ck.get("hold_route") or "same walk (last 15%)",
           "people": int(len(set(y))), "windows": int(len(win))}
    print(f"\n{res['model']}: {res['people']} people, {len(win)} windows, test = {res['test']}", flush=True)
    lp0 = logp(net, W, F, win, v)
    res["none"] = spans(lp0, y, T, win, allw)
    if v not in M.NO_INTENSITY_VARIANTS:
        res["intensity off"] = spans(logp(net, W, F, win, v, intensity=False), y, T, win, allw)

    people = np.array(sorted(set(y)))
    half = np.isin(y, people[::2])                               # alternate ids: two halves of the people
    # first half in time of every held-out recording
    rec = T["trk_scene"][win[:, 0]]
    t = T["t"][win[:, 1]]
    early = np.zeros(len(win), bool)
    for r in np.unique(rec):
        m = rec == r
        early[m] = t[m] <= np.median(t[m])
    res["none, second half"] = spans(lp0, y, T, win, ~early)
    for a in (1.0, 0.5):
        lp = np.zeros_like(lp0)
        for h in (half, ~half):                                  # stats from the other half, score this half
            lp[h] = logp(adapt(net, F, win[~h], v, a), W, F, win[h], v)
        res[f"BN other people a={a}"] = spans(lp, y, T, win, allw)
        res[f"BN first half a={a}"] = spans(logp(adapt(net, F, win[early], v, a), W, F, win, v), y, T, win, ~early)
    for k, d in res.items():
        if isinstance(d, dict):
            print(f"  {k:24s}" + "".join(f"{s}: {a:.3f} ({n:4d})  " if a is not None else f"{s}: n/a  "
                                          for s, (a, n) in d.items()), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_newwalk.json"))
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count())
    T = M.load(a.tracks)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F = M.Frames(T, dev)
    out = [run(p, T, F, dev) for p in a.models]
    json.dump(out, open(a.out, "w"), indent=1)
    print("->", a.out)


if __name__ == "__main__":
    main()
