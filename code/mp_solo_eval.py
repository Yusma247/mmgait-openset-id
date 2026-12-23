"""Single-person accuracy: one person walking alone, held-out walking: the last 15% of each solo recording, or,
for models trained with --hold-route, the whole held-out recordings on that route (a different recording).

Choosing among all enrolled people, scored on
  3 s    one window
  10 s   8 consecutive windows of the same recording (hop 1 s), log-probabilities averaged
  30 s   28 consecutive windows
  60 s   58 consecutive windows
  person all of a person's held-out walking pooled
Also reported per route (fixed_route / free_route walks scored apart) under by_route.
Same-session: the held-out walking comes from the same recordings as the training walking.

python mp_solo_eval.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt [--tracks ../prepared_pg_tracks_full.npz]
"""
import argparse, json, os

import numpy as np
import torch

import mp_data as M
import paths
from mp_core import SCALE, load_model

SPANS = {"3 s": 1, "10 s": 8, "30 s": 28, "60 s": 58}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--out", default=None, help="json (default: next to the model, *_solo.json)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, W, classes, ck = load_model(a.model, dev)
    T = M.load(a.tracks)
    F = M.Frames(T, dev)
    cidx = {c: i for i, c in enumerate(classes)}
    if ck.get("hold_route"):                                    # same selection as mp_train.py --hold-route
        k_all = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] == 0))[0]
        rt = np.array([str(x) for x in T["scene_route"]])[T["trk_scene"][k_all]]
        lab = T["trk_label"][k_all]
        both = set(lab[rt == ck["hold_route"]].tolist()) & set(lab[rt != ck["hold_route"]].tolist())
        va = k_all[(rt == ck["hold_route"]) & np.isin(lab, sorted(both))]
    else:
        va = np.where((T["trk_band"] == ck["band"]) & (T["trk_kind"] == 0) & (T["trk_split"] == 1))[0]
    win = M.build_windows(T, va)
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            zs.append(torch.nn.functional.normalize(net(M.prepare(x, c, ck["variant"], train=False)), dim=1).cpu().numpy())
    cos = np.concatenate(zs) @ W.T
    lp = SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))
    y = np.array([cidx.get(int(T["trk_label"][k]), -1) for k in win[:, 0]])
    keep = y >= 0
    res = {"model": os.path.basename(a.model), "band": ck["band"], "variant": int(ck["variant"]),
           "held_out": ck.get("hold_route") or "last 15% of each recording",
           "people": int(len(set(y[keep]))), "windows": int(keep.sum())}
    rec = T["trk_scene"][win[:, 0]]                              # blocks inside one recording, in time order
    route = np.array([str(x) for x in T["scene_route"]])[rec]
    res["by_route"] = {}
    for name, L in SPANS.items():
        hits, hroute = [], []
        for r in np.unique(rec[keep]):
            idx = np.where((rec == r) & keep)[0]
            idx = idx[np.argsort(T["t"][win[idx, 1]], kind="stable")]
            for s in range(0, len(idx) - L + 1, L):
                b = idx[s:s + L]
                hits.append(lp[b].mean(0).argmax() == y[b[0]])
                hroute.append(route[b[0]])
        hits, hroute = np.array(hits), np.array(hroute)
        res[name] = float(hits.mean()) if len(hits) else None
        res[f"{name} blocks"] = int(len(hits))
        for ro in sorted(set(route[keep])):                      # the same score, fixed and free route walks apart
            m = hroute == ro
            res["by_route"].setdefault(ro, {})[name] = float(hits[m].mean()) if m.any() else None
            res["by_route"][ro][f"{name} blocks"] = int(m.sum())
    res["person"] = float(np.mean([lp[(y == p)].mean(0).argmax() == p for p in np.unique(y[keep])]))
    print(json.dumps(res))
    json.dump(res, open(a.out or a.model[:-3] + "_solo.json", "w"), indent=1)


if __name__ == "__main__":
    main()
