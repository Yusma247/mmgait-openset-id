"""Windows over tracked person-frames (prepared_pg_tracks_*.npz from mp_scenes.py)
and the GPU-side input preparation for the ablation variants.

Variants (cumulative):
  0  x, y, z, doppler                     (same 4 channels as the earlier work)
  1  + log intensity                      (5 channels)
  2  + point flow: Doppler change to the nearest point of the next frame (HDNet)
  4  v1 channels (xyz, Doppler, log intensity) + the augmentation of 3, WITHOUT the flow channel
  5  variant 4 + PERSISTENT neighbour contamination: in 70% of training windows a second person walks
       0.3-1.2 m away for the whole window and supplies 0-30% of the points (what a crowded scene does)
  3  + sparsity augmentation: keep 40-100% of the real points, xyz jitter, and a few
       stray points from another person near this one (training only)

All variants: per frame, resample to 64 points the same way pg_prep.py does (every
real point once, then repeats), then subtract the frame mean on every channel;
training adds the same yaw (+-15 deg) / mirror augmentation as data.WindowSet.
Everything runs batched on the GPU (the npz frames are pre-padded to 64 points).
"""
import math

import numpy as np
import torch

from data import NSTEPS

STEP = 10
AUG_VARIANTS = (3, 4, 5)      # training-time sparsity augmentation
FLOW_VARIANTS = (2, 3)     # point-flow channel
MAX_SPAN_S = NSTEPS * 0.1 * 1.5       # a window may not bridge a gap longer than this
CHANNELS = {0: 4, 1: 5, 2: 6, 3: 6, 4: 5, 5: 5}


def load(path):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def build_windows(T, tracks, step=STEP):
    """(track, start_frame) for windows of NSTEPS consecutive stored frames of a track
    spanning <= MAX_SPAN_S (tracks can coast through missed frames)."""
    out = []
    for k in tracks:
        a, b = int(T["trk_off"][k]), int(T["trk_off"][k + 1])
        t = T["t"]
        for s in range(a, b - NSTEPS + 1, step):
            if t[s + NSTEPS - 1] - t[s] <= MAX_SPAN_S:
                out.append((k, s))
    return np.array(out, np.int64).reshape(-1, 2)


def window_labels(T, win, true_frames=False):
    """Person id per window: track label, or (composite) majority of the frames' true ids."""
    if not true_frames:
        return T["trk_label"][win[:, 0]].astype(np.int64)
    idx = win[:, 1:2] + np.arange(NSTEPS)[None]
    tru = T["true"][idx]
    out = np.empty(len(win), np.int64)
    for i, row in enumerate(tru):
        v, c = np.unique(row, return_counts=True)
        out[i] = v[np.argmax(c)]
    return out


class Frames:
    """Holds X/cnt on the device; gathers a batch of windows."""

    def __init__(self, T, device):
        self.X = torch.from_numpy(T["X"]).to(device)              # (F, 64, 5) half
        self.cnt = torch.from_numpy(T["cnt"].astype(np.int64)).to(device)
        self.device = device

    def gather(self, starts):
        idx = torch.as_tensor(starts, device=self.device)[:, None] + torch.arange(NSTEPS, device=self.device)
        return self.X[idx].float(), self.cnt[idx]                 # (B,T,64,5), (B,T)


def prepare(x, cnt, variant, train, gen=None):
    """x (B,T,64,5) uncentred padded points, cnt (B,T) real counts -> model input (B,T,64,C)."""
    B, T_, N, _ = x.shape
    dev = x.device
    rnd = lambda *s: torch.rand(*s, device=dev, generator=gen)
    valid = torch.arange(N, device=dev)[None, None] < cnt[..., None]       # (B,T,N)

    if train and variant in AUG_VARIANTS:
        p = 0.4 + 0.6 * rnd(B, 1, 1)
        keep = valid & (rnd(B, T_, N) < p)
        ok = keep.sum(-1, keepdim=True) >= 3
        valid = torch.where(ok, keep, valid)

    # resample: valid points first in random order, then cyclic repeats (pg_prep style)
    key = rnd(B, T_, N) + (~valid).float() * 2
    order = key.argsort(-1)
    n = valid.sum(-1, keepdim=True).clamp(min=1)
    j = torch.arange(N, device=dev)[None, None] % n
    idx = order.gather(-1, j)
    x = x.gather(2, idx[..., None].expand(-1, -1, -1, x.shape[-1])).clone()

    if train:
        th = (rnd(B) * 2 - 1) * (math.pi / 12)
        c, s = th.cos()[:, None, None], th.sin()[:, None, None]
        x0, x1 = x[..., 0].clone(), x[..., 1].clone()
        x[..., 0] = x0 * c - x1 * s
        x[..., 1] = x0 * s + x1 * c
        flip = (rnd(B) < 0.5)[:, None, None]
        x[..., 0] = torch.where(flip, -x[..., 0], x[..., 0])
    if train and variant in AUG_VARIANTS:
        x[..., :3] += torch.randn(x[..., :3].shape, device=dev, generator=gen) * 0.03
        # stray points from another window's person, placed near this person
        donor = x.roll(1, 0)
        k = (rnd(B, T_) < 0.3)[..., None] & (torch.arange(N, device=dev)[None, None] < 1 + (rnd(B, T_, 1) * 4).long())
        cen = x[..., :2].mean(2, keepdim=True)
        dcen = donor[..., :2].mean(2, keepdim=True)
        moved = donor.clone()
        moved[..., :2] = donor[..., :2] - dcen + cen + torch.randn(B, T_, 1, 2, device=dev, generator=gen) * 0.4
        x = torch.where(k[..., None], moved, x)
        if variant == 5:
            q = rnd(B, 1, 1) * 0.3 * (rnd(B, 1, 1) < 0.7)                     # share of contaminated points
            ang = rnd(B, 1, 1, 1) * 2 * math.pi
            off = (0.3 + 0.9 * rnd(B, 1, 1, 1)) * torch.cat([ang.cos(), ang.sin()], -1)   # fixed for the window
            moved = donor.clone()
            moved[..., :2] = donor[..., :2] - dcen + cen + off
            m = rnd(B, T_, N) < q
            x = torch.where(m[..., None], moved, x)

    feats = [x[..., :4]]
    if variant >= 1:
        feats.append(torch.log1p(x[..., 4:5].clamp(min=0)))
    f = torch.cat(feats, -1)
    f = f - f.mean(2, keepdim=True)
    if variant in FLOW_VARIANTS:
        a, b = f[:, :-1, :, :3], f[:, 1:, :, :3]
        nn_idx = torch.cdist(a.reshape(-1, N, 3), b.reshape(-1, N, 3)).argmin(-1).reshape(B, T_ - 1, N)
        d_next = f[:, 1:, :, 3].gather(-1, nn_idx)
        flow = torch.zeros(B, T_, N, 1, device=dev)
        flow[:, :-1, :, 0] = d_next - f[:, :-1, :, 3]
        f = torch.cat([f, flow], -1)
    return f
