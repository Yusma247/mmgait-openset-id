"""Pretrain GaitNet on people-gait's 77Ghz_radar tracks using GE2E (Generalized
End-to-End) loss (Wan et al. 2018, originally for speaker verification) instead of
ArcFace, as an alternative to xr_pretrain.py.

Why: ArcFace keeps a FIXED global weight vector per class (model.ArcFace.W), which ties
the pretrained model to one specific closed set of identities -- fine for classifying
the SAME people again, but with only 33 pretrain classes we found (xr_finetune.py,
same-radar-new-people control) that this doesn't generalise to genuinely new people:
fine-tuning on unseen identities underperformed training from scratch, even with a
verified non-collapsed checkpoint. GE2E never has a stored per-class vector: every
batch computes its own speaker (here: subject) centroids on the fly from whichever
classes/windows happen to be sampled, so there is nothing in the loss itself tied to a
fixed class count -- the same reason GE2E-trained speaker-verification systems
routinely deploy on speakers never seen in training.

Batch construction: each step samples N_CLASSES subjects and M_PER_CLASS windows per
subject (all of the 33 pretrain-pool classes are used every step, since N is small
enough here that we don't need to sub-sample classes).

Writes: results/runs_xr/pretrain_ge2e_seed{seed}.pt
        dict(net=net.state_dict(), finetune_subjects=[...], seed=seed)
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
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
P.add_argument("--steps-per-epoch", type=int, default=50)
P.add_argument("--m-per-class", type=int, default=6, help="windows per subject per batch")
P.add_argument("--lr", type=float, default=2e-3)
P.add_argument("--emb", type=int, default=128)
A = P.parse_args()

torch.manual_seed(A.seed); np.random.seed(A.seed)
rng = np.random.default_rng(A.seed)
torch.set_num_threads(os.cpu_count() or 2)
os.makedirs(A.out, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[xr_pretrain_ge2e seed{A.seed}] device: {DEVICE}", flush=True)

paths.require(A.npz, "prepared_peoplegait_64pts.npz (run pg_prep.py first)")
D = D_.load(A.npz)
if D["devices"] is None:
    raise SystemExit("prepared_peoplegait_64pts.npz has no 'devices' field -- re-run pg_prep.py")

finetune_subjects = xr_split.pick_finetune_subjects(D, A.seed, A.n_finetune_subjects)
pool_tracks = xr_split.pretrain_pool_tracks(D, finetune_subjects)
pool_labels = sorted(set(int(D["labels"][t]) for t in pool_tracks))
lmap = {g: i for i, g in enumerate(pool_labels)}
n_classes = len(pool_labels)
print(f"[xr_pretrain_ge2e seed{A.seed}] held out {len(finetune_subjects)} finetune subjects: "
      f"{finetune_subjects}", flush=True)
print(f"[xr_pretrain_ge2e seed{A.seed}] {len(pool_tracks)} pretrain-pool 77Ghz tracks, "
      f"{n_classes} classes", flush=True)
assert not (set(int(D["labels"][t]) for t in pool_tracks) & set(finetune_subjects)), \
    "pretrain pool leaked a held-out finetune subject"

win = D_.build_windows(D, pool_tracks)
win_labels = np.array([lmap[int(D["labels"][t])] for t, _ in win])
by_class = [np.where(win_labels == c)[0] for c in range(n_classes)]
min_per_class = min(len(idx) for idx in by_class)
print(f"[xr_pretrain_ge2e seed{A.seed}] windows/class: min={min_per_class} "
      f"max={max(len(idx) for idx in by_class)}", flush=True)
if min_per_class < A.m_per_class:
    raise SystemExit(f"a pretrain-pool class has only {min_per_class} windows, "
                     f"need >= --m-per-class ({A.m_per_class})")

ds = D_.WindowSet(D, win, None, train=True)  # label_map unused: we group by win_labels below


def sample_batch():
    """N=n_classes subjects x M windows each, batched as (N*M, T, Npts, C)."""
    xs = []
    for c in range(n_classes):
        idx = rng.choice(by_class[c], A.m_per_class, replace=False)
        xs += [ds[i][0] for i in idx]
    return torch.stack(xs).to(DEVICE)  # (n_classes * M, T, Npts, C)


class GE2ELoss(nn.Module):
    """Softmax variant (Wan et al. 2018, Eq. 6 + Sec 2.1): similarity to the OWN class's
    centroid excludes the sample itself (otherwise trivially inflated); similarity to
    every OTHER class uses that class's full centroid. w is kept positive (the paper
    clamps after each step) so the loss can't trivially minimise by shrinking w to 0."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(10.0))
        self.b = nn.Parameter(torch.tensor(-5.0))

    def forward(self, z, n_classes, m):
        z = z.view(n_classes, m, -1)                       # (N, M, D), already unit-norm
        sum_ = z.sum(1, keepdim=True)                        # (N, 1, D)
        centroid = F.normalize(sum_.squeeze(1), dim=-1)      # (N, D) -- re-normalise: averaging
        centroid_excl = F.normalize((sum_ - z) / (m - 1), dim=-1)  # (N, M, D), leave-one-out
        # unit vectors isn't itself unit-norm, and GE2E's similarity is true cosine.
        z_flat = z.reshape(n_classes * m, -1)                # (N*M, D)
        sim_all = z_flat @ centroid.t()                      # (N*M, N) -- vs every class's full centroid
        sim_excl = (z * centroid_excl).sum(-1)               # (N, M) -- own class, leave-one-out
        sim = sim_all.view(n_classes, m, n_classes).clone()
        diag = torch.arange(n_classes, device=z.device)
        sim[diag, :, diag] = sim_excl
        logits = self.w * sim + self.b                       # (N, M, N)
        target = torch.arange(n_classes, device=z.device).repeat_interleave(m)
        return torch.nn.functional.cross_entropy(logits.view(n_classes * m, n_classes), target)


net = GaitNet(emb_dim=A.emb).to(DEVICE)
ge2e = GE2ELoss().to(DEVICE)
opt = torch.optim.AdamW(list(net.parameters()) + list(ge2e.parameters()), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, epochs=A.epochs, steps_per_epoch=A.steps_per_epoch)

log = []
for ep in range(A.epochs):
    net.train(); ge2e.train(); t0 = time.time(); tot = 0.0
    for _ in range(A.steps_per_epoch):
        x = sample_batch()
        opt.zero_grad()
        z = net(x)
        loss = ge2e(z, n_classes, A.m_per_class)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(ge2e.parameters()), max_norm=1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            ge2e.w.clamp_(min=1e-6)
        tot += loss.item()
    log.append(dict(epoch=ep, loss=tot / A.steps_per_epoch, secs=time.time() - t0))
    print(f"[xr_pretrain_ge2e seed{A.seed}] ep{ep:02d} loss {tot/A.steps_per_epoch:.3f} "
          f"w={ge2e.w.item():.2f} b={ge2e.b.item():.2f} ({time.time()-t0:.0f}s)", flush=True)

net.eval()
with torch.no_grad():
    x0 = sample_batch()
    z0 = net(x0)
    collapse_std = z0.std(0).mean().item()
print(f"[xr_pretrain_ge2e seed{A.seed}] final-embedding across-batch std: {collapse_std:.6f} "
      f"({'LOOKS COLLAPSED -- do not use this checkpoint' if collapse_std < 0.005 else 'ok'})",
      flush=True)

ckpt_path = os.path.join(A.out, f"pretrain_ge2e_seed{A.seed}.pt")
torch.save(dict(net=net.to("cpu").state_dict(), finetune_subjects=finetune_subjects, seed=A.seed,
                train_log=log, collapse_std=collapse_std), ckpt_path)
print(f"[xr_pretrain_ge2e seed{A.seed}] done -> {ckpt_path}", flush=True)
