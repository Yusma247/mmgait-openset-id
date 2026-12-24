"""Windows over tracked person-frames (prepared_pg_tracks_*.npz from mp_scenes.py)
and the GPU-side input preparation for the ablation variants.

Variants (0-3 build on each other; 4-8 are separate recipes described per line):
  0  x, y, z, doppler                     (same 4 channels as the earlier work)
  1  + log intensity                      (5 channels)
  2  + point flow: Doppler change to the nearest point of the next frame (HDNet)
  4  v1 channels (xyz, Doppler, log intensity) + the augmentation of 3, WITHOUT the flow channel
  5  variant 4 + PERSISTENT neighbour contamination: in 70% of training windows a second person walks
       0.3-1.2 m away for the whole window and supplies 0-30% of the points (what a crowded scene does)
  6  variant 4 made independent of where the radar stands (for other rooms): each window is rotated so
       the person walks along +x (direction fitted to the track centroids), Doppler (speed along the line to
       the radar) is converted to speed along the walking direction by dividing by cos(angle between walking
       direction and line of sight, floored at 0.3), and that |cos| is a 6th channel (how reliable it is)
  7  FUSED radars only (band "fused", mp_fusion.py): variant 4 + which radar each point came from
       (0 = 77 GHz, 1 = 60 GHz; Doppler is radial to that radar)
  3  variant 2 + sparsity augmentation: keep 40-100% of the real points, xyz jitter, and a few
       stray points from another person near this one (training only)
  8  variant 4 + the frame's mean Doppler as an extra channel, NOT centred. Every other variant subtracts
       the frame mean from every channel, which removes the bulk radial (walking) speed
  9  STACKED frames only (prepared_pg_tracks_stack*_<band>.npz, mp_stack.py): variant 4 + the 6th channel
       dt (time offset of each point's source frame, 0 = the frame's own points), NOT centred
  11 variant 4 WITHOUT intensity (x, y, z, Doppler + the same augmentation): does received power carry
       session cues (clothing, recording day) that do not transfer to a new walk?

All variants: per frame, resample to the stored number of points (64, or --np in mp_scenes.py) the way
pg_prep.py does (every real point once, then repeats), then subtract the frame mean on every channel;
training adds the same yaw (+-15 deg) / mirror augmentation as data.WindowSet.
Everything runs batched on the GPU (the npz frames are pre-padded).
"""
import math

import numpy as np
import torch

from data import NSTEPS

STEP = 10
AUG_VARIANTS = (3, 4, 5, 6, 7, 8, 9, 11)     # training-time sparsity augmentation
FLOW_VARIANTS = (2, 3)     # point-flow channel
MAX_SPAN_S = NSTEPS * 0.1 * 1.5       # a window may not bridge a gap longer than this
CHANNELS = {0: 4, 1: 5, 2: 6, 3: 6, 4: 5, 5: 5, 6: 6, 7: 6, 8: 6, 9: 6, 11: 4}
NO_INTENSITY_VARIANTS = (0, 11)
SPEED_VARIANTS = (8,)
SOURCE_VARIANTS = (7,)
STACK_VARIANTS = (9,)
HEADING_VARIANTS = (6,)
MIN_COS = 0.3       # |cos| floor when converting radial Doppler to speed along the walking direction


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


def heading_normalise(x, valid):
    """x (B,T,N,5) uncentred points in radar coordinates (radar at the origin). Returns (B,T,N,6):
    positions rotated so the window's walking direction is +x, Doppler divided by cos(heading vs line of
    sight), and |cos| as channel 5."""
    B, T_, N, _ = x.shape
    w = valid.float()
    cen = (x[..., :2] * w[..., None]).sum(2) / w.sum(2, keepdim=True).clamp(min=1)      # (B,T,2)
    tt = torch.arange(T_, device=x.device, dtype=x.dtype) - (T_ - 1) / 2
    has = (w.sum(2) > 0).float()                                                        # frames with points
    vel = ((cen - (cen * has[..., None]).sum(1, keepdim=True) / has.sum(1, keepdim=True)[..., None].clamp(min=1))
           * (tt[None, :, None] * has[..., None])).sum(1)                                # LS slope (B,2)
    h = vel / vel.norm(dim=1, keepdim=True).clamp(min=1e-6)
    h = torch.where(vel.norm(dim=1, keepdim=True) > 1e-6, h, torch.tensor([1.0, 0.0], device=x.device))
    los = x[..., :2] / x[..., :2].norm(dim=-1, keepdim=True).clamp(min=1e-3)         # line of sight per point
    cos = (los * h[:, None, None]).sum(-1)                                              # (B,T,N)
    den = torch.where(cos >= 0, cos.clamp(min=MIN_COS), cos.clamp(max=-MIN_COS))
    out = torch.empty(B, T_, N, 6, device=x.device, dtype=x.dtype)
    c, s = h[:, 0, None, None], h[:, 1, None, None]
    out[..., 0] = x[..., 0] * c + x[..., 1] * s          # rotate by -heading
    out[..., 1] = -x[..., 0] * s + x[..., 1] * c
    out[..., 2] = x[..., 2]
    out[..., 3] = x[..., 3] / den
    out[..., 4] = x[..., 4]
    out[..., 5] = cos.abs()
    return out, h


def prepare(x, cnt, variant, train, gen=None):
    """x (B,T,64,5) uncentred padded points, cnt (B,T) real counts -> model input (B,T,64,C)."""
    B, T_, N, _ = x.shape
    dev = x.device
    rnd = lambda *s: torch.rand(*s, device=dev, generator=gen)
    valid = torch.arange(N, device=dev)[None, None] < cnt[..., None]       # (B,T,N)
    if variant in HEADING_VARIANTS:
        x, rel = heading_normalise(x, valid)

    if train and variant in AUG_VARIANTS:
        p = 0.4 + 0.6 * rnd(B, 1, 1)
        keep = valid & (rnd(B, T_, N) < p)
        ok = keep.sum(-1, keepdim=True) >= 3
        valid = torch.where(ok, keep, valid)

    # resample: valid points first in random order, then cyclic repeats (pg_prep style)
    if train:
        key = rnd(B, T_, N)
    else:
        # evaluation: a pseudo-random order computed from each point's own values, so a window is resampled
        # the same way whatever script, batch or device scores it (with the global RNG, two evaluations of
        # one model differed by ~0.01 in set recall, up to 0.03 for one N)
        h = (x[..., :4].float() * torch.tensor([12.9898, 78.233, 37.719, 4.581], device=dev)).sum(-1)
        key = torch.frac(torch.sin(h) * 43758.5453).abs()
    key = key + (~valid).float() * 2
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
        ax = 1 if variant in HEADING_VARIANTS else 0     # heading frame: mirror left/right, never the walking direction
        x[..., ax] = torch.where(flip, -x[..., ax], x[..., ax])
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
    if variant not in NO_INTENSITY_VARIANTS:
        feats.append(torch.log1p(x[..., 4:5].clamp(min=0)))
    f = torch.cat(feats, -1)
    bulk = f[..., 3:4].mean(2, keepdim=True).expand(-1, -1, N, -1)      # frame-mean Doppler (walking speed)
    f = f - f.mean(2, keepdim=True)
    if variant in SPEED_VARIANTS:
        f = torch.cat([f, bulk], -1)
    if variant in HEADING_VARIANTS or variant in SOURCE_VARIANTS or variant in STACK_VARIANTS:
        f = torch.cat([f, x[..., 5:6]], -1)              # reliability / radar-source channel, not centred
    if variant in FLOW_VARIANTS:
        a, b = f[:, :-1, :, :3], f[:, 1:, :, :3]
        nn_idx = torch.cdist(a.reshape(-1, N, 3), b.reshape(-1, N, 3)).argmin(-1).reshape(B, T_ - 1, N)
        d_next = f[:, 1:, :, 3].gather(-1, nn_idx)
        flow = torch.zeros(B, T_, N, 1, device=dev)
        flow[:, :-1, :, 0] = d_next - f[:, :-1, :, 3]
        f = torch.cat([f, flow], -1)
    return f
