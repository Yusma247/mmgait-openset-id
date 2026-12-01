"""Feasibility check for LUPI/hallucination-style 77Ghz->60Ghz transfer: is 77Ghz
information actually predictable from 60Ghz input? (The Bootstrapped-Chains-for-LUPI
2026 paper's explicit condition for this family of methods to work at all.)

Method: time-align each subject's simultaneously-recorded 60Ghz and 77Ghz frames (same
walk, same instant, different radar -- confirmed earlier this session), build paired
windows, then train a small network to predict the GE2E-pretrained 77Ghz model's
embedding of the 77Ghz window FROM the 60Ghz window alone (cosine-similarity loss). If
trained pairs beat shuffled (mismatched) pairs by a wide margin at eval time, 77Ghz
content is predictable from 60Ghz and a hallucination-network approach is worth
building. If not, it mostly isn't, regardless of how fancy the architecture is.

Uses ALL 47 both-band subjects (not just the pretrain-pool/finetune split) since this
is a signal-predictability diagnostic, not an identity model -- no identity leakage risk.
"""
import os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D_
import paths
import xr_split
from model import GaitNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[lupi_feasibility] device: {DEVICE}", flush=True)

D = D_.load(str(paths.PG_PREPARED))
subjects = xr_split.both_band_ids(D)
print(f"[lupi_feasibility] {len(subjects)} both-band subjects", flush=True)


def track_timestamps(track_idx):
    """Re-derive the per-row timestamp for a track's slice in D['X'] by re-reading its
    raw CSV (pg_prep.py doesn't keep timestamps, but row order == sorted unique frame_no
    order, so this recovers exact alignment)."""
    path = paths.PEOPLE_GAIT / str(D["tracks"][track_idx])
    raw = np.genfromtxt(path, delimiter=",", skip_header=1)
    if raw.ndim == 1:
        raw = raw[None, :]
    raw = raw[~np.isnan(raw).any(1)]
    frame_no = raw[:, 0]
    h, mi, s = raw[:, 10], raw[:, 11], raw[:, 12]
    t = h * 3600 + mi * 60 + s
    uniq_fno, first_idx = np.unique(frame_no, return_index=True)
    return t[first_idx]  # one timestamp per unique frame_no, same order as D['X'] rows


NSTEPS = D_.NSTEPS
pairs = []  # list of (global_60_window_start, global_77_frame_indices[NSTEPS])
t0 = time.time()
for si, s in enumerate(subjects):
    t60 = xr_split._subject_tracks(D, s, "60Ghz_radar")
    t77 = xr_split._subject_tracks(D, s, "77Ghz_radar")
    for tr60 in t60:
        ts60 = track_timestamps(tr60)
        base60 = int(D["offsets"][tr60])
        for tr77 in t77:
            ts77 = track_timestamps(tr77)
            base77 = int(D["offsets"][tr77])
            # only pair tracks with overlapping time ranges (same room/route visit)
            lo, hi = max(ts60.min(), ts77.min()), min(ts60.max(), ts77.max())
            if hi - lo < NSTEPS / 10:
                continue
            # nearest-neighbour match: for every 60Ghz frame, closest 77Ghz frame in time
            idx77 = np.searchsorted(ts77, ts60)
            idx77 = np.clip(idx77, 1, len(ts77) - 1)
            left, right = idx77 - 1, idx77
            use_left = np.abs(ts60 - ts77[left]) < np.abs(ts60 - ts77[right])
            nearest77 = np.where(use_left, left, right)
            time_err = np.abs(ts60 - ts77[nearest77])
            ok = time_err < 0.08  # within ~1 frame period
            for start in range(0, len(ts60) - NSTEPS + 1, D_.STEP):
                sl = slice(start, start + NSTEPS)
                if ok[sl].all():
                    pairs.append((base60 + start, base77 + nearest77[sl].copy()))
    if (si + 1) % 10 == 0:
        print(f"[lupi_feasibility] aligned {si+1}/{len(subjects)} subjects, "
              f"{len(pairs)} paired windows so far ({time.time()-t0:.0f}s)", flush=True)

print(f"[lupi_feasibility] {len(pairs)} total paired 60Ghz<->77Ghz windows "
      f"({time.time()-t0:.0f}s)", flush=True)
if len(pairs) < 200:
    raise SystemExit("too few paired windows to run a meaningful feasibility check")

rng = np.random.default_rng(0)
idx = rng.permutation(len(pairs))
n_val = max(len(pairs) // 10, 50)
val_idx, train_idx = idx[:n_val], idx[n_val:]


def make_batch(which_idx, batch_n):
    sel = rng.choice(which_idx, batch_n, replace=False)
    x60_list, x77_list = [], []
    for i in sel:
        s60, f77 = pairs[i]
        x60_list.append(D["X"][s60:s60 + NSTEPS])
        x77_list.append(D["X"][f77])
    return (torch.from_numpy(np.stack(x60_list).astype(np.float32)),
            torch.from_numpy(np.stack(x77_list).astype(np.float32)))


teacher77 = GaitNet(emb_dim=128)
ckpt = torch.load(str(paths.RUNS_XR / "pretrain_ge2e_seed0.pt"), map_location="cpu")
teacher77.load_state_dict(ckpt["net"])
teacher77 = teacher77.to(DEVICE).eval()
for p in teacher77.parameters():
    p.requires_grad_(False)

predictor = GaitNet(emb_dim=128).to(DEVICE)  # fresh: predicts 77Ghz-teacher embedding from 60Ghz input
opt = torch.optim.AdamW(predictor.parameters(), lr=2e-3, weight_decay=1e-4)
EPOCHS, STEPS_PER_EPOCH, BATCH = 15, 40, 32
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH)

for ep in range(EPOCHS):
    predictor.train(); tot = 0.0
    for _ in range(STEPS_PER_EPOCH):
        x60, x77 = make_batch(train_idx, BATCH)
        x60, x77 = x60.to(DEVICE), x77.to(DEVICE)
        with torch.no_grad():
            z77 = teacher77(x77)
        z_pred = predictor(x60)
        loss = 1 - (z_pred * z77).sum(-1).mean()  # 1 - cosine similarity
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tot += loss.item()
    print(f"[lupi_feasibility] ep{ep:02d} train 1-cos {tot/STEPS_PER_EPOCH:.4f}", flush=True)

predictor.eval()
with torch.no_grad():
    x60, x77 = make_batch(val_idx, min(len(val_idx), 256))
    x60, x77 = x60.to(DEVICE), x77.to(DEVICE)
    z_pred = predictor(x60)
    z77 = teacher77(x77)
    matched_cos = (z_pred * z77).sum(-1)
    shuffled_cos = (z_pred * z77[torch.randperm(len(z77))]).sum(-1)

print(f"\n[lupi_feasibility] held-out matched-pair cosine sim: "
      f"mean={matched_cos.mean().item():.4f} std={matched_cos.std().item():.4f}")
print(f"[lupi_feasibility] held-out SHUFFLED (mismatched) cosine sim: "
      f"mean={shuffled_cos.mean().item():.4f} std={shuffled_cos.std().item():.4f}")
gap = matched_cos.mean().item() - shuffled_cos.mean().item()
print(f"[lupi_feasibility] gap: {gap:+.4f} "
      f"({'77Ghz content IS predictable from 60Ghz -- hallucination approach worth building' if gap > 0.05 else 'little to no predictability -- hallucination approach unlikely to help'})")
