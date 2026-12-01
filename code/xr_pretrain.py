"""Pretrain GaitNet+ArcFace on people-gait's 77Ghz_radar tracks, excluding the subjects
held out for the 60Ghz fine-tune/eval comparison (xr_finetune.py). Optionally folds in
mmGait10's own tracks as extra classes (--joint) -- off by default, since mmGait10's
point-cloud scale differs substantially from people-gait's (the same domain gap that
collapsed embeddings in the earlier mmGait10->people-gait zero-shot check), so mixing
both into one batch-normalised backbone is a real risk, not assumed to work.

The subject split depends only on --seed (not on the enrolment budget), so pretraining
is done once per seed here and reused by xr_finetune.py across all three budgets.

Writes: results/runs_xr/pretrain_seed{seed}.pt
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
from model import GaitNet, ArcFace


class Decoder(nn.Module):
    """Reconstructs the (T, N, C) windowed point cloud from the embedding z. Forces z to
    retain real point-cloud structure, not just whatever a 33-class split finds convenient
    -- see the --recon-weight discussion below for why this is worth trying."""

    def __init__(self, emb_dim, t_steps, n_points, c_feats):
        super().__init__()
        self.t_steps, self.n_points, self.c_feats = t_steps, n_points, c_feats
        self.net = nn.Sequential(nn.Linear(emb_dim, 512), nn.ReLU(inplace=True),
                                 nn.Linear(512, t_steps * n_points * c_feats))

    def forward(self, z):
        out = self.net(z)
        return out.view(-1, self.t_steps, self.n_points, self.c_feats)


def chamfer_distance(pred, target):
    """Symmetric nearest-neighbour distance between two (B, T, N, C) point sets, matched
    independently per (batch, frame) slice -- points within a frame are unordered, but
    frames themselves are a meaningful sequence, so no matching across frames."""
    B, T, N, C = pred.shape
    p = pred.reshape(B * T, N, C)
    t = target.reshape(B * T, N, C)
    d2 = ((p.unsqueeze(2) - t.unsqueeze(1)) ** 2).sum(-1)  # (B*T, N, N)
    return d2.min(2).values.mean() + d2.min(1).values.mean()

P = argparse.ArgumentParser()
P.add_argument("--npz", default=str(paths.PG_PREPARED))
P.add_argument("--npz-mmgait", default=str(paths.PREPARED))
P.add_argument("--out", default=str(paths.RUNS_XR))
P.add_argument("--seed", type=int, default=0)
P.add_argument("--n-finetune-subjects", type=int, default=xr_split.N_FINETUNE)
P.add_argument("--epochs", type=int, default=20)
P.add_argument("--batch", type=int, default=32)
P.add_argument("--lr", type=float, default=2e-3)
P.add_argument("--emb", type=int, default=128)
P.add_argument("--joint", action="store_true", help="also pretrain on mmGait10's own tracks")
P.add_argument("--recon-weight", type=float, default=0.0,
               help="weight for a Chamfer point-cloud reconstruction auxiliary loss (0 = off, "
                    "matching the original recipe). Literature search (person re-ID/face "
                    "verification generalising to unseen identities) suggests margin losses "
                    "like ArcFace only generalise well to NEW identities when pretrained on a "
                    "large, diverse identity pool (thousands+) -- ours has only 33. A "
                    "reconstruction loss doesn't need identity diversity to be useful: it "
                    "forces the embedding to retain real point-cloud structure instead of only "
                    "whatever happens to separate these 33 specific people, as a cheaper way "
                    "to discourage identity-specific overfitting. Try e.g. 1.0.")
P.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
A = P.parse_args()
if os.name == "nt" and A.workers:
    print("[warn] --workers ignored on Windows; using 0", flush=True)
    A.workers = 0

torch.manual_seed(A.seed); np.random.seed(A.seed)
torch.set_num_threads(os.cpu_count() or 2)
os.makedirs(A.out, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[xr_pretrain seed{A.seed}] device: {DEVICE}", flush=True)

paths.require(A.npz, "prepared_peoplegait_64pts.npz (run pg_prep.py first)")
D = D_.load(A.npz)
if D["devices"] is None:
    raise SystemExit("prepared_peoplegait_64pts.npz has no 'devices' field -- re-run pg_prep.py")

finetune_subjects = xr_split.pick_finetune_subjects(D, A.seed, A.n_finetune_subjects)
pool_tracks = xr_split.pretrain_pool_tracks(D, finetune_subjects)
pool_labels = sorted(set(int(D["labels"][t]) for t in pool_tracks))
lmap = {g: i for i, g in enumerate(pool_labels)}
n_classes = len(pool_labels)
print(f"[xr_pretrain seed{A.seed}] held out {len(finetune_subjects)} finetune subjects: "
      f"{finetune_subjects}", flush=True)
print(f"[xr_pretrain seed{A.seed}] {len(pool_tracks)} pretrain-pool 77Ghz tracks, "
      f"{n_classes} classes", flush=True)
assert not (set(int(D["labels"][t]) for t in pool_tracks) & set(finetune_subjects)), \
    "pretrain pool leaked a held-out finetune subject"

win = D_.build_windows(D, pool_tracks)
datasets = [D_.WindowSet(D, win, lmap, train=True)]

if A.joint:
    paths.require(A.npz_mmgait, "prepared_64pts.npz (mmGait10 -- run code/prep.py first)")
    Dmm = D_.load(A.npz_mmgait)
    mm_offset = n_classes
    mm_labels = sorted(set(int(l) for l in Dmm["labels"]))
    mm_lmap = {g: i + mm_offset for i, g in enumerate(mm_labels)}
    mm_win = D_.build_windows(Dmm, np.arange(len(Dmm["offsets"]) - 1))
    datasets.append(D_.WindowSet(Dmm, mm_win, mm_lmap, train=True))
    n_classes += len(mm_labels)
    print(f"[xr_pretrain seed{A.seed}] --joint: +{len(mm_labels)} mmGait10 classes "
          f"-> {n_classes} total", flush=True)

train_set = datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)
loader = torch.utils.data.DataLoader(train_set, batch_size=A.batch, shuffle=True,
                                     num_workers=A.workers, drop_last=True)

net = GaitNet(emb_dim=A.emb).to(DEVICE)
head = ArcFace(A.emb, n_classes).to(DEVICE)
params = list(net.parameters()) + list(head.parameters())
decoder = None
if A.recon_weight > 0:
    decoder = Decoder(A.emb, D_.NSTEPS, D["X"].shape[1], D["X"].shape[2]).to(DEVICE)
    params += list(decoder.parameters())
opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, epochs=A.epochs,
                                            steps_per_epoch=max(len(loader), 1))

VAR_WEIGHT = 0.5

log = []
for ep in range(A.epochs):
    net.train(); head.train()
    if decoder is not None:
        decoder.train()
    t0 = time.time(); tot = tot_cls = tot_var = tot_rec = nb = 0
    for x, y, _, _ in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        z = net(x)
        cls_loss = head(z, y)
        # ArcFace's cross-entropy only penalises embedding DIRECTION relative to the
        # class prototypes -- nothing in it stops every sample from collapsing toward
        # the SAME direction if that happens to be an easier fit than real separation,
        # which gradient clipping alone didn't prevent (33 classes, ~2 tracks/class is a
        # much sparser regime than mmGait10's own 6-class training). Observed without this
        # term: a checkpoint whose final embedding is a near-constant direction regardless
        # of input (across-batch std ~1e-6). A hinge penalty on std (tried first) wasn't
        # steep enough near zero -- the model satisfied it by nudging std up to barely
        # pass the threshold rather than genuinely diversifying. -log(std) diverges at
        # collapse, giving a much stronger gradient away from it (gradient clipping above
        # keeps this safe even when std starts near zero).
        var_loss = (-torch.log(z.std(0) + 1e-6)).mean()
        loss = cls_loss + VAR_WEIGHT * var_loss
        rec_loss = torch.zeros(())
        if decoder is not None:
            rec_loss = chamfer_distance(decoder(z), x)
            loss = loss + A.recon_weight * rec_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step(); sched.step()
        tot += loss.item(); tot_cls += cls_loss.item(); tot_var += var_loss.item()
        tot_rec += rec_loss.item(); nb += 1
    log.append(dict(epoch=ep, loss=tot / max(nb, 1), cls_loss=tot_cls / max(nb, 1),
                    var_loss=tot_var / max(nb, 1), rec_loss=tot_rec / max(nb, 1),
                    secs=time.time() - t0))
    print(f"[xr_pretrain seed{A.seed}] ep{ep:02d} loss {tot/max(nb,1):.3f} "
          f"(cls {tot_cls/max(nb,1):.3f} var {tot_var/max(nb,1):.4f} "
          f"rec {tot_rec/max(nb,1):.4f}) ({time.time()-t0:.0f}s)", flush=True)

net.eval()
with torch.no_grad():
    x0, _, _, _ = next(iter(loader))
    z0 = net(x0.to(DEVICE))
    collapse_std = z0.std(0).mean().item()
print(f"[xr_pretrain seed{A.seed}] final-embedding across-batch std: {collapse_std:.6f} "
      f"({'LOOKS COLLAPSED -- do not use this checkpoint' if collapse_std < 0.005 else 'ok'})",
      flush=True)

ckpt_path = os.path.join(A.out, f"pretrain_seed{A.seed}.pt")
torch.save(dict(net=net.to("cpu").state_dict(), finetune_subjects=finetune_subjects, seed=A.seed,
                train_log=log, joint=A.joint, collapse_std=collapse_std), ckpt_path)
print(f"[xr_pretrain seed{A.seed}] done -> {ckpt_path}", flush=True)
