"""Pseudo-labels from the real multi-person recordings (no new data collection).

Each recording lists WHO is present. In every 30 s chunk the tracks are named one-to-one using
only those people, and the most confident names become training labels. Only EVEN-numbered
scenes are used, so the odd-numbered ones stay a clean test set (mp_inference.py --scenes odd).

python mp_pseudo.py --model model.pt [--model other.pt] --keep 0.5 --out pseudo_77.npz
"""
import argparse

import numpy as np
import torch

import mp_data as M
import paths
from mp_error_analysis import CHUNK_S, MIN_CHUNK_WINDOWS, window_logp
from mp_inference import assign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="repeat to ensemble")
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--keep", type=float, default=0.5, help="share of the most confident tracks to keep")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = M.load(a.tracks); F = M.Frames(T, dev)
    band = torch.load(a.model[0], map_location="cpu")["band"]
    scene_ok = (T["trk_scene"] % 2 == 0)
    win = M.build_windows(T, np.where((T["trk_band"] == band) & (T["trk_kind"] == 2) & scene_ok)[0])
    lps = []
    for m in a.model:
        lp, classes, _ = window_logp(m, T, F, win, dev)
        lps.append(lp)
    lp = np.mean(lps, 0)
    cidx = {c: i for i, c in enumerate(classes)}
    scene = T["trk_scene"][win[:, 0]]
    wt = T["t"][win[:, 1]]
    found = []                                  # (margin, window indices, person id)
    for s in np.unique(scene):
        ws = np.where(scene == s)[0]
        cols = np.array(sorted(cidx[int(v)] for v in T["scene_ids"][s].split("_") if int(v) in cidx))
        if len(cols) < 2:
            continue
        chunk = ((wt[ws] - wt[ws].min()) // CHUNK_S).astype(int)
        for c in np.unique(chunk):
            wc = ws[chunk == c]
            if len(wc) < MIN_CHUNK_WINDOWS:
                continue
            units = [wc[win[wc, 0] == k] for k in np.unique(win[wc, 0])]
            units = sorted(units, key=len, reverse=True)[:len(cols)]
            ids, C = assign(units, lp, cols)
            for u, pid in ids.items():
                if len(units[u]) < MIN_CHUNK_WINDOWS:
                    continue
                col = list(cols).index(pid)
                margin = float(C[u][col] - np.delete(C[u], col).max())
                found.append((margin, units[u], classes[pid]))
    found.sort(key=lambda r: -r[0])
    found = found[:int(round(a.keep * len(found)))]
    sel = np.concatenate([r[1] for r in found])
    lab = np.concatenate([np.full(len(r[1]), r[2]) for r in found])
    np.savez(a.out, win=win[sel], label=lab, band=band)
    print(f"{band}: {len(found)} tracks, {len(sel)} pseudo-labelled windows, {len(np.unique(lab))} people -> {a.out}")


if __name__ == "__main__":
    main()
