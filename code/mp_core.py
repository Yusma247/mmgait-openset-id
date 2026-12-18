"""Shared pieces of the multi-person evaluation, so every script computes them the same way.

  window_logp(model, T, F, win)   per-window log-probabilities over the model's identities, CACHED on
                                  disk (results/cache/) by model file, tracks file and window list
  chunk_ids(T, win)               (scene, 30 s chunk) of every window
  chunk_units(win, wc, k)         the k tracks with most windows in one chunk (lists of window indices)
  assign(units, lp, cols)         one-to-one naming of tracks among identity columns `cols`
  group_half(T)                   0/1 per scene, the same for every recording of one group (room + people)
"""
import hashlib, os, zlib

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from model import build_net

SCALE = 16.0            # cosine -> logit scale (the training head's scale)
CHUNK_S = 30.0          # evaluation unit: tracks alive in the same 30 s must be different people
MIN_CHUNK_WINDOWS = 3
CACHE = paths.RESULTS / "cache"
CACHE_VERSION = 2       # bump when the evaluation inputs change (2: seeded eval resampling)


def load_model(path, dev="cpu"):
    ck = torch.load(path, map_location="cpu")
    net = build_net(ck.get("arch", "pointnet-tcn"), emb_dim=ck["emb"], cin=ck["cin"])
    net.load_state_dict(ck["net"]); net.to(dev).eval()
    W = torch.nn.functional.normalize(ck["W"], dim=1).numpy()
    return net, W, list(ck["classes"]), ck


def _code_hash():
    """the evaluation inputs depend on this code; a change here must not return old cached results"""
    h = hashlib.sha1()
    for f in ("mp_data.py", "model.py", "mp_core.py"):
        h.update(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f), "rb").read())
    return h.hexdigest()[:12]


def _key(path, T, win, extra=""):
    st = os.stat(path)
    h = hashlib.sha1()
    h.update(f"v{CACHE_VERSION}|{_code_hash()}|{os.path.abspath(path)}|{st.st_size}|{st.st_mtime_ns}|"
             f"{T['X'].shape}|{extra}".encode())
    for k in ("trk_off", "t"):                     # fingerprint of the tracks file (a rebuild changes these)
        h.update(np.ascontiguousarray(T[k]).tobytes())
    h.update(np.ascontiguousarray(win).tobytes())
    return h.hexdigest()[:20]


def window_logp(path, T, F, win, dev="cpu", mode="as recorded", cache=True):
    """(log-probabilities (windows, identities), identities, checkpoint). mode: 'as recorded' | 'shuffled'
    (frame order permuted) | 'frozen' (middle frame repeated); only 'as recorded' is cached."""
    f = CACHE / (_key(path, T, win, f"{mode}|{torch.device(dev).type}") + ".npz")
    ck = torch.load(path, map_location="cpu")
    if cache and mode == "as recorded" and f.exists():
        d = np.load(f)
        return d["lp"], list(d["classes"]), ck
    net, W, classes, ck = load_model(path, dev)
    g = torch.Generator().manual_seed(0)
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            if mode == "shuffled":
                p = torch.argsort(torch.rand(x.shape[0], x.shape[1], generator=g), 1).to(x.device)
                x = x.gather(1, p[:, :, None, None].expand_as(x)); c = c.gather(1, p)
            elif mode == "frozen":
                mid = x.shape[1] // 2
                x = x[:, mid:mid + 1].expand_as(x).contiguous(); c = c[:, mid:mid + 1].expand_as(c).contiguous()
            zs.append(net(M.prepare(x, c, ck["variant"], train=False)).cpu().numpy())
    cos = (np.concatenate(zs) if zs else np.zeros((0, W.shape[1]), np.float32)) @ W.T
    lp = (SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))).astype(np.float32)
    if cache and mode == "as recorded":
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, lp=lp, classes=np.array(classes))
        os.replace(tmp, f)                             # atomic: an interrupted run leaves no half file
    return lp, classes, ck


def chunk_ids(T, win):
    """scene of every window and its 30 s chunk index (from the scene's first window)."""
    scene = T["trk_scene"][win[:, 0]]
    wt = T["t"][win[:, 1]]
    chunk = np.zeros(len(win), np.int64)
    for s in np.unique(scene):
        m = scene == s
        chunk[m] = ((wt[m] - wt[m].min()) // CHUNK_S).astype(np.int64)
    return scene, chunk


def chunk_units(win, wc, k, min_windows=1):
    """tracks of chunk `wc` (window indices) as lists of window indices, the k with most windows."""
    units = [wc[win[wc, 0] == t] for t in np.unique(win[wc, 0])]
    units = [u for u in units if len(u) >= min_windows]
    return sorted(units, key=len, reverse=True)[:k]


def assign(units, lp, cols):
    """one-to-one naming of the units using only identity columns `cols` (Hungarian on mean log-prob).
    Returns ({unit index: identity column}, C (units, len(cols)))."""
    cols = np.asarray(cols)
    C = np.stack([lp[u][:, cols].mean(0) for u in units])
    ri, ci = linear_sum_assignment(-C)
    return {int(i): int(cols[j]) for i, j in zip(ri, ci)}, C


def group_half(T):
    """0 or 1 per scene. Every recording of the same group (same room and people; most groups were recorded
    twice) gets the same value, so a group never sits on both sides of a tune/test or pseudo-label/test split.
    Within each (band, kind, N) the groups are ordered by a fixed hash and alternated, so the halves are balanced."""
    S = len(T["scene_kind"])
    key = [f"{T['scene_room'][s]}|{'_'.join(sorted(str(T['scene_ids'][s]).split('_')))}" for s in range(S)]
    half = np.zeros(S, np.int64)
    for stratum in set(zip(T["scene_band"], T["scene_kind"], T["scene_n"])):
        ss = [s for s in range(S) if (T["scene_band"][s], T["scene_kind"][s], T["scene_n"][s]) == stratum]
        groups = sorted({key[s] for s in ss}, key=lambda g: zlib.crc32(g.encode()))
        side = {g: i % 2 for i, g in enumerate(groups)}
        for s in ss:
            half[s] = side[key[s]]
    return half
