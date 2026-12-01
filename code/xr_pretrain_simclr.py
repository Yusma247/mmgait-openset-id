"""Pretrain GaitNet on people-gait's 77Ghz_radar tracks with a SimCLR-style contrastive
loss (Chen et al. 2020) instead of any identity-supervised loss (ArcFace or GE2E).

Why: both ArcFace and GE2E still need identity labels for the pretrain-pool classes, and
even GE2E (which fixed the negative-transfer problem) only has 33 identities to learn
from. Contrastive instance discrimination needs NO identity labels at all -- the
"positive pair" is just two independently augmented views of the SAME window, and
negatives are every other window in the batch. This means pretraining data isn't limited
by how many DISTINCT PEOPLE are available, only by how many WINDOWS are (we have ~75
tracks' worth, i.e. thousands of windows) -- directly sidestepping the identity-scarcity
bottleneck diagnosed in xr_finetune.py's same-radar-new-people control experiment,
rather than working around it with a better-suited loss the way GE2E did.

Augmentations reused from data.WindowSet(train=True): random yaw, left/right mirror,
15% point dropout. Still restricted to the same pretrain-pool tracks (seed-dependent
split from xr_split.py) as xr_pretrain.py/xr_pretrain_ge2e.py, even though this method
doesn't technically need the identity-disjoint split -- keeps the comparison fair and
avoids any held-out-subject leakage into the backbone.

Writes: results/runs_xr/pretrain_simclr_seed{seed}.pt
        dict(net=net.state_dict(), finetune_subjects=[...], seed=seed)
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F

import data as D_
import paths
import xr_split
from model import GaitNet

P = argparse.ArgumentParser()
P.add_argument("--npz", default=str(paths.PG_PREPARED))
P.add_argument("--out", default=str(paths.RUNS_XR))
P.add_argument("--seed", type=int, default=0)
P.add_argument("--n-finetune-subjects", type=int, default=xr_split.N_FINETUNE)
P.add_argument("--epochs", type=int, default=20)
P.add_argument("--batch", type=int, default=64)
P.add_argument("--lr", type=float, default=2e-3)
P.add_argument("--emb", type=int, default=128)
P.add_argument("--temperature", type=float, default=0.1)
A = P.parse_args()

torch.manual_seed(A.seed); np.random.seed(A.seed)
torch.set_num_threads(os.cpu_count() or 2)
os.makedirs(A.out, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[xr_pretrain_simclr seed{A.seed}] device: {DEVICE}", flush=True)

paths.require(A.npz, "prepared_peoplegait_64pts.npz (run pg_prep.py first)")
D = D_.load(A.npz)
if D["devices"] is None:
    raise SystemExit("prepared_peoplegait_64pts.npz has no 'devices' field -- re-run pg_prep.py")

finetune_subjects = xr_split.pick_finetune_subjects(D, A.seed, A.n_finetune_subjects)
pool_tracks = xr_split.pretrain_pool_tracks(D, finetune_subjects)
print(f"[xr_pretrain_simclr seed{A.seed}] held out {len(finetune_subjects)} finetune subjects: "
      f"{finetune_subjects}", flush=True)
print(f"[xr_pretrain_simclr seed{A.seed}] {len(pool_tracks)} pretrain-pool 77Ghz tracks "
      f"(no identity labels used)", flush=True)
assert not (set(int(D["labels"][t]) for t in pool_tracks) & set(finetune_subjects)), \
    "pretrain pool leaked a held-out finetune subject"

win = D_.build_windows(D, pool_tracks)
# label_map=None: identity is irrelevant here, only the window index matters (it's its
# own "class of one", matched against a second independently-augmented view of itself).
ds = D_.WindowSet(D, win, None, train=True)
rng = np.random.default_rng(A.seed)
steps_per_epoch = max(len(win) // A.batch, 1)
print(f"[xr_pretrain_simclr seed{A.seed}] {len(win)} windows, "
      f"{steps_per_epoch} steps/epoch", flush=True)


def sample_two_views():
    """Two independently-augmented views of the SAME randomly-chosen windows: WindowSet
    draws a fresh random augmentation on every __getitem__ call, so fetching the same
    index twice gives two different (yaw, mirror, dropout) draws for free."""
    idx = rng.choice(len(win), A.batch, replace=False)
    x1 = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    x2 = torch.stack([ds[i][0] for i in idx]).to(DEVICE)
    return x1, x2


def nt_xent(z1, z2, temperature):
    """SimCLR's NT-Xent loss: for each view, its positive is the OTHER view of the same
    window; negatives are every other window's both views in the batch."""
    B = z1.shape[0]
    z = torch.cat([z1, z2], 0)                       # (2B, D), both already L2-normalised
    sim = z @ z.t() / temperature                     # (2B, 2B)
    sim.fill_diagonal_(-1e9)                           # exclude self-similarity
    # positive of row i (i<B) is row i+B, and vice versa
    pos_idx = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(z1.device)
    return F.cross_entropy(sim, pos_idx)


net = GaitNet(emb_dim=A.emb).to(DEVICE)
opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, epochs=A.epochs,
                                            steps_per_epoch=steps_per_epoch)

log = []
for ep in range(A.epochs):
    net.train(); t0 = time.time(); tot = nb = 0
    for _ in range(steps_per_epoch):
        x1, x2 = sample_two_views()
        opt.zero_grad()
        z1, z2 = net(x1), net(x2)
        loss = nt_xent(z1, z2, A.temperature)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        opt.step(); sched.step()
        tot += loss.item(); nb += 1
    log.append(dict(epoch=ep, loss=tot / max(nb, 1), secs=time.time() - t0))
    print(f"[xr_pretrain_simclr seed{A.seed}] ep{ep:02d} loss {tot/max(nb,1):.3f} "
          f"({time.time()-t0:.0f}s)", flush=True)

net.eval()
with torch.no_grad():
    x0, _ = sample_two_views()
    z0 = net(x0)
    collapse_std = z0.std(0).mean().item()
print(f"[xr_pretrain_simclr seed{A.seed}] final-embedding across-batch std: {collapse_std:.6f} "
      f"({'LOOKS COLLAPSED -- do not use this checkpoint' if collapse_std < 0.005 else 'ok'})",
      flush=True)

ckpt_path = os.path.join(A.out, f"pretrain_simclr_seed{A.seed}.pt")
torch.save(dict(net=net.to("cpu").state_dict(), finetune_subjects=finetune_subjects, seed=A.seed,
                train_log=log, collapse_std=collapse_std), ckpt_path)
print(f"[xr_pretrain_simclr seed{A.seed}] done -> {ckpt_path}", flush=True)
