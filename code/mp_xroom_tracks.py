"""Cross-room test scored per walk instead of per 3 s window (CPU, no training).

For a model trained with --hold-room, rebuilds exactly the held-out set (the people recorded in both
rooms, their recordings in the held-out room) and names each person by averaging log-probabilities
over: one window (3 s), K consecutive windows (~K+2 s), one track, and a whole recording.

python mp_xroom_tracks.py ../results/run_mp_xroom/*.pt
"""
import argparse, json, os

import numpy as np
import torch

import mp_data as M
import paths
from mp_error_analysis import window_logp

KS = (1, 5, 10, 30)          # consecutive windows (hop 1 s): ~3, 7, 12, 32 s


def held_out(T, band, room, classes):
    is_band = T["trk_band"] == band
    rm = np.array([str(x) for x in T["scene_room"]])[T["trk_scene"]]
    k_all = np.where(is_band & (T["trk_kind"] == 0))[0]
    lab = T["trk_label"]
    shared = set(lab[k_all][rm[k_all] == "room1"].tolist()) & set(lab[k_all][rm[k_all] == "room2"].tolist())
    cross = k_all[(rm[k_all] == room) & np.isin(lab[k_all], sorted(shared)) & np.isin(lab[k_all], classes)]
    return cross, sorted(shared)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    a = ap.parse_args()
    dev = torch.device("cpu")
    T = M.load(a.tracks); F = M.Frames(T, dev)
    rows = []
    for m in sorted(a.models):
        ck = torch.load(m, map_location="cpu")
        room = json.load(open(m[:-3] + ".json"))["args"]["hold_room"]
        cross, shared = held_out(T, ck["band"], room, list(ck["classes"]))
        win = M.build_windows(T, cross)                      # hop 10 frames = 1 s
        lp, classes, _ = window_logp(m, T, F, win, dev)
        cl = np.array(classes)
        y = T["trk_label"][win[:, 0]]
        scene = T["trk_scene"][win[:, 0]]
        r = dict(model=os.path.basename(m), people=len(shared), windows=len(win))
        for K in KS:                                         # K consecutive windows of one track
            hits = []
            for k in np.unique(win[:, 0]):
                w = np.where(win[:, 0] == k)[0]
                for s in range(0, len(w) - K + 1, K):
                    hits.append(cl[lp[w[s:s + K]].mean(0).argmax()] == y[w[0]])
            r[f"{K} win"] = (float(np.mean(hits)), len(hits))
        th = [(cl[lp[np.where(win[:, 0] == k)[0]].mean(0).argmax()] == y[np.where(win[:, 0] == k)[0][0]])
              for k in np.unique(win[:, 0]) if (win[:, 0] == k).sum() >= 3]
        r["track"] = (float(np.mean(th)), len(th))
        rh = [(cl[lp[scene == s].mean(0).argmax()] == y[scene == s][0]) for s in np.unique(scene)]
        r["recording"] = (float(np.mean(rh)), len(rh))
        rows.append(r)
    cols = [f"{K} win" for K in KS] + ["track", "recording"]
    print("cross-room accuracy (held-out room, 48 identities, chance ~0.02); (n) = number of decisions")
    print(f"{'model':48s} " + " ".join(f"{c:>14s}" for c in cols))
    for r in rows:
        print(f"{r['model']:48s} " + " ".join(f"{r[c][0]:7.3f} ({r[c][1]:4d})" for c in cols))
    json.dump(rows, open(paths.RESULTS / "mp_xroom_tracks.json", "w"), indent=1, default=float)
    print("\nwindow hop = 1 s, so K windows cover about K+2 s; 'recording' = all of a person's held-out walk")


if __name__ == "__main__":
    main()
