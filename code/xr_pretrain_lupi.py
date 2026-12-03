"""Cross-band hallucination network: Learning Using Privileged Information (Vapnik &
Vashist 2009) applied to 77Ghz->60Ghz transfer. 77Ghz is the "privileged" modality --
available during training (people-gait's paired recordings), not at deployment (your
board is 60Ghz-only). The earlier feasibility check (xr_lupi_feasibility.py) confirmed
77Ghz content IS predictable from 60Ghz input (matched-pair cosine 0.831 vs shuffled
0.619, +0.212 gap) -- this script builds the actual architecture that result justified.

Architecture (intermediate fusion, per OS-MD 2023's finding that this beats simple
output-logit addition):
  - backbone: a GaitNet's .frame/.temporal submodules, applied to the 60Ghz window,
    stopped at the 256-dim pooled feature (BEFORE GaitNet's own head) -- this is
    "ordinary_feat", using only 60Ghz input, same as at deployment.
  - teacher: a frozen, GE2E-pretrained GaitNet (77Ghz), applied to the time-aligned
    77Ghz window, pooled feature extracted the same way -- "teacher_feat".
  - hallucination_head: small MLP, ordinary_feat (256) -> predicted teacher_feat (256).
    Trained with a cosine loss against the REAL teacher_feat (only available at
    training time, from people-gait's paired recordings).
  - fusion_head: concat(ordinary_feat, hallucinated_feat) (512) -> embedding (emb_dim),
    replacing GaitNet's own head. This is what actually gets used for identity (GE2E)
    loss, and is what the deployed (60Ghz-only) model runs at inference -- hallucinated
    features never need real 77Ghz input once trained.

Self-contained (pretrain + finetune-vs-scratch in one script, unlike xr_pretrain_ge2e.py
+ xr_finetune.py) because the deployed architecture differs from plain GaitNet's
state_dict shape (512-dim fusion input instead of 256), so xr_finetune.py's loader
doesn't directly apply.

Pretraining depends only on --seed (the pretrain-pool/finetune-subject split), not on
--budget-s, so it's cached to results/runs_xr/pretrain_lupi_seed{seed}.pt and reused
across budgets for the same seed -- avoids re-running the ~15min alignment+pretrain
phase for every budget point in a seed x budget grid.

Writes: results/runs_xr/result_lupi_seed{seed}_b{budget_s}.json
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D_
import paths
import xr_split
from model import GaitNet, ArcFace

P = argparse.ArgumentParser()
P.add_argument("--npz", default=str(paths.PG_PREPARED))
P.add_argument("--out", default=str(paths.RUNS_XR))
P.add_argument("--seed", type=int, default=0)
P.add_argument("--budget-s", type=int, required=True, choices=xr_split.BUDGETS_S)
P.add_argument("--teacher-ckpt", default=None, help="defaults to pretrain_ge2e_seed{seed}.pt")
P.add_argument("--pretrain-epochs", type=int, default=15)
P.add_argument("--pretrain-steps-per-epoch", type=int, default=40)
P.add_argument("--m-per-class", type=int, default=4)
P.add_argument("--halluc-weight", type=float, default=1.0)
P.add_argument("--finetune-epochs", type=int, default=20)
P.add_argument("--finetune-batch", type=int, default=16)
P.add_argument("--lr", type=float, default=2e-3)
P.add_argument("--lr-finetune", type=float, default=2e-4)
P.add_argument("--emb", type=int, default=128)
P.add_argument("--force-repretrain", action="store_true", help="ignore any cached pretrain_lupi_seed{seed}.pt")
A = P.parse_args()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tag = f"seed{A.seed}_b{A.budget_s}"
print(f"[xr_lupi {tag}] device: {DEVICE}", flush=True)
torch.manual_seed(A.seed); np.random.seed(A.seed)
rng = np.random.default_rng(A.seed)
os.makedirs(A.out, exist_ok=True)

D = D_.load(str(paths.PG_PREPARED))
NSTEPS = D_.NSTEPS
finetune_subjects = xr_split.pick_finetune_subjects(D, A.seed, xr_split.N_FINETUNE)
pool_tracks = xr_split.pretrain_pool_tracks(D, finetune_subjects)
pool_labels_all = sorted(set(int(D["labels"][t]) for t in pool_tracks))
both_band = set(xr_split.both_band_ids(D))
pool_labels = [g for g in pool_labels_all if g in both_band]  # need 60Ghz too, for pairing
lmap = {g: i for i, g in enumerate(pool_labels)}
n_classes = len(pool_labels)
print(f"[xr_lupi {tag}] held out {len(finetune_subjects)} finetune subjects", flush=True)
print(f"[xr_lupi {tag}] {n_classes}/{len(pool_labels_all)} pretrain-pool subjects have "
      f"both bands (needed to pair with a 77Ghz teacher signal)", flush=True)
assert not (set(pool_labels) & set(finetune_subjects)), "pretrain pool leaked a held-out subject"


def track_timestamps(track_idx):
    path = paths.PEOPLE_GAIT / str(D["tracks"][track_idx])
    raw = np.genfromtxt(path, delimiter=",", skip_header=1)
    if raw.ndim == 1:
        raw = raw[None, :]
    raw = raw[~np.isnan(raw).any(1)]
    frame_no = raw[:, 0]
    h, mi, s = raw[:, 10], raw[:, 11], raw[:, 12]
    t = h * 3600 + mi * 60 + s
    _, first_idx = np.unique(frame_no, return_index=True)
    return t[first_idx]


def pooled_feat(backbone, x):
    """GaitNet's forward up to the 256-dim pooled feature, before its own head."""
    B, T, N, C = x.shape
    f = backbone.frame(x.reshape(B * T, N, C)).reshape(B, T, -1).transpose(1, 2)
    f = backbone.temporal(f)
    return torch.cat([f.mean(2), f.max(2).values], 1)  # (B, 2*C)


class HallucinationNet(nn.Module):
    """Deployed (60Ghz-only) architecture: backbone -> [ordinary_feat, hallucinated_feat]
    -> fusion head -> embedding. Also exposes ordinary_feat/hallucinated_feat for the
    auxiliary privileged-information loss during training."""

    def __init__(self, emb_dim, feat_dim=256):
        super().__init__()
        self.backbone = GaitNet(emb_dim=emb_dim)  # .frame/.temporal reused; its own .head is unused
        self.halluc_head = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU(inplace=True),
                                         nn.Linear(feat_dim, feat_dim))
        self.fusion_head = nn.Sequential(nn.Linear(2 * feat_dim, 256), nn.BatchNorm1d(256),
                                         nn.ReLU(inplace=True), nn.Dropout(0.2),
                                         nn.Linear(256, emb_dim))

    def forward(self, x60):
        ordinary = pooled_feat(self.backbone, x60)
        halluc = self.halluc_head(ordinary)
        z = F.normalize(self.fusion_head(torch.cat([ordinary, halluc], 1)), dim=1)
        return z, halluc


def ge2e_loss(z, n_classes, m):
    z = z.view(n_classes, m, -1)
    sum_ = z.sum(1, keepdim=True)
    centroid = F.normalize(sum_.squeeze(1), dim=-1)
    centroid_excl = F.normalize((sum_ - z) / (m - 1), dim=-1)
    z_flat = z.reshape(n_classes * m, -1)
    sim_all = z_flat @ centroid.t()
    sim_excl = (z * centroid_excl).sum(-1)
    sim = sim_all.view(n_classes, m, n_classes).clone()
    diag = torch.arange(n_classes, device=z.device)
    sim[diag, :, diag] = sim_excl
    logits = ge2e_W * sim + ge2e_b
    target = torch.arange(n_classes, device=z.device).repeat_interleave(m)
    return F.cross_entropy(logits.view(n_classes * m, n_classes), target)


net = HallucinationNet(A.emb).to(DEVICE)
ge2e_W = nn.Parameter(torch.tensor(10.0, device=DEVICE))
ge2e_b = nn.Parameter(torch.tensor(-5.0, device=DEVICE))
lupi_ckpt_path = os.path.join(A.out, f"pretrain_lupi_seed{A.seed}.pt")

if os.path.exists(lupi_ckpt_path) and not A.force_repretrain:
    ckpt = torch.load(lupi_ckpt_path, map_location="cpu")
    net.load_state_dict(ckpt["net"])
    collapse_std = ckpt["collapse_std"]
    print(f"[xr_lupi {tag}] loaded cached hallucination-net pretrain from {lupi_ckpt_path} "
          f"(collapse_std={collapse_std:.6f})", flush=True)
else:
    pairs_by_class = {c: [] for c in range(n_classes)}  # class -> list of (60_start, 77_frame_idx[NSTEPS])
    t0 = time.time()
    for s in pool_labels:
        c = lmap[s]
        for tr60 in xr_split._subject_tracks(D, s, "60Ghz_radar"):
            ts60 = track_timestamps(tr60)
            base60 = int(D["offsets"][tr60])
            for tr77 in xr_split._subject_tracks(D, s, "77Ghz_radar"):
                ts77 = track_timestamps(tr77)
                base77 = int(D["offsets"][tr77])
                lo, hi = max(ts60.min(), ts77.min()), min(ts60.max(), ts77.max())
                if hi - lo < NSTEPS / 10:
                    continue
                idx77 = np.clip(np.searchsorted(ts77, ts60), 1, len(ts77) - 1)
                left, right = idx77 - 1, idx77
                nearest77 = np.where(np.abs(ts60 - ts77[left]) < np.abs(ts60 - ts77[right]), left, right)
                ok = np.abs(ts60 - ts77[nearest77]) < 0.08
                for start in range(0, len(ts60) - NSTEPS + 1, D_.STEP):
                    sl = slice(start, start + NSTEPS)
                    if ok[sl].all():
                        pairs_by_class[c].append((base60 + start, base77 + nearest77[sl].copy()))
    print(f"[xr_lupi {tag}] aligned {sum(len(v) for v in pairs_by_class.values())} paired "
          f"60<->77Ghz windows across {n_classes} classes ({time.time()-t0:.0f}s)", flush=True)
    min_per_class = min(len(v) for v in pairs_by_class.values())
    if min_per_class < A.m_per_class:
        raise SystemExit(f"a pretrain class has only {min_per_class} paired windows, "
                         f"need >= --m-per-class ({A.m_per_class})")

    def sample_lupi_batch():
        xs60, xs77, ys = [], [], []
        for c in range(n_classes):
            chosen = [pairs_by_class[c][i] for i in rng.choice(len(pairs_by_class[c]), A.m_per_class, replace=False)]
            for s60, f77 in chosen:
                xs60.append(D["X"][s60:s60 + NSTEPS]); xs77.append(D["X"][f77]); ys.append(c)
        x60 = torch.from_numpy(np.stack(xs60).astype(np.float32)).to(DEVICE)
        x77 = torch.from_numpy(np.stack(xs77).astype(np.float32)).to(DEVICE)
        y = torch.tensor(ys, dtype=torch.long, device=DEVICE)
        return x60, x77, y

    teacher_ckpt_path = A.teacher_ckpt or str(paths.RUNS_XR / f"pretrain_ge2e_seed{A.seed}.pt")
    paths.require(teacher_ckpt_path, "a GE2E pretrain checkpoint (run xr_pretrain_ge2e.py first)")
    teacher = GaitNet(emb_dim=A.emb)
    teacher.load_state_dict(torch.load(teacher_ckpt_path, map_location="cpu")["net"])
    teacher = teacher.to(DEVICE).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(list(net.parameters()) + [ge2e_W, ge2e_b], lr=A.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, epochs=A.pretrain_epochs,
                                                steps_per_epoch=A.pretrain_steps_per_epoch)

    print(f"[xr_lupi {tag}] pretraining hallucination network ({A.pretrain_epochs} epochs)...", flush=True)
    for ep in range(A.pretrain_epochs):
        net.train(); t0 = time.time(); tot_id = tot_hal = 0.0
        for _ in range(A.pretrain_steps_per_epoch):
            x60, x77, y = sample_lupi_batch()
            with torch.no_grad():
                teacher_feat = pooled_feat(teacher, x77)
            z, halluc = net(x60)
            id_loss = ge2e_loss(z, n_classes, A.m_per_class)
            hal_loss = 1 - F.cosine_similarity(halluc, teacher_feat, dim=-1).mean()
            loss = id_loss + A.halluc_weight * hal_loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(net.parameters()) + [ge2e_W, ge2e_b], max_norm=1.0)
            opt.step(); sched.step()
            with torch.no_grad():
                ge2e_W.clamp_(min=1e-6)
            tot_id += id_loss.item(); tot_hal += hal_loss.item()
        print(f"[xr_lupi {tag}] ep{ep:02d} id_loss {tot_id/A.pretrain_steps_per_epoch:.3f} "
              f"halluc_loss(1-cos) {tot_hal/A.pretrain_steps_per_epoch:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)

    net.eval()
    with torch.no_grad():
        x60, _, _ = sample_lupi_batch()
        z0, _ = net(x60)
        collapse_std = z0.std(0).mean().item()
    print(f"[xr_lupi {tag}] final-embedding across-batch std: {collapse_std:.6f} "
          f"({'LOOKS COLLAPSED' if collapse_std < 0.005 else 'ok'})", flush=True)

    torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()},
                    collapse_std=collapse_std, seed=A.seed), lupi_ckpt_path)
    print(f"[xr_lupi {tag}] cached hallucination-net pretrain to {lupi_ckpt_path}", flush=True)

# ---------------- fine-tune (hallucination-pretrained) vs scratch on 60Ghz ----------------
subjects = finetune_subjects
lmap_ft = {s: i for i, s in enumerate(subjects)}
K = len(subjects)
enrol_all, test_all = [], []
touched_enrol, touched_test = set(), set()
for s in subjects:
    ew, tw = xr_split.enrol_test_windows(D, s, A.budget_s, device="60Ghz_radar")
    enrol_all.append(ew); test_all.append(tw)
    for t, start in ew:
        touched_enrol.update((int(t), f) for f in range(start, start + NSTEPS))
    for t, start in tw:
        touched_test.update((int(t), f) for f in range(start, start + NSTEPS))
assert not (touched_enrol & touched_test), "enrolment/test windows overlap -- leakage"
enrol_win = np.concatenate(enrol_all, 0)
test_win = np.concatenate(test_all, 0)
print(f"[xr_lupi {tag}] {K} subjects, {len(enrol_win)} enrolment windows, "
      f"{len(test_win)} test windows", flush=True)

train_loader = torch.utils.data.DataLoader(
    D_.WindowSet(D, enrol_win, lmap_ft, train=True), batch_size=A.finetune_batch, shuffle=True)
test_loader = torch.utils.data.DataLoader(D_.WindowSet(D, test_win, lmap_ft, train=False), batch_size=64)


def freeze_bn_stats(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.eval()


@torch.no_grad()
def closed_set_acc(embed_fn, head):
    correct = total = 0
    for x, y, _, _ in test_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = head.cosine(embed_fn(x)).argmax(1)
        correct += (pred == y).sum().item(); total += len(y)
    return correct / max(total, 1)


results = {}
# "halluc_scratch" isolates architecture complexity from the privileged-information
# benefit: same bigger HallucinationNet architecture as lupi_finetune, but randomly
# initialised and trained with the SAME aggressive recipe as plain "scratch" (not the
# conservative finetune recipe) -- if this scores as low as plain scratch, the extra
# complexity isn't the bottleneck; if it scores as low as lupi_finetune did relative to
# plain scratch, complexity (not the distillation) explains the gap.
for regime in ["scratch", "halluc_scratch", "lupi_finetune"]:
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    if regime == "scratch":
        model = GaitNet(emb_dim=A.emb).to(DEVICE)
        embed_fn = lambda x: model(x)
    elif regime == "halluc_scratch":
        model = HallucinationNet(A.emb).to(DEVICE)
        embed_fn = lambda x: model(x)[0]
    else:
        model = HallucinationNet(A.emb).to(DEVICE)
        model.backbone.load_state_dict(net.backbone.state_dict())
        model.halluc_head.load_state_dict(net.halluc_head.state_dict())
        model.fusion_head.load_state_dict(net.fusion_head.state_dict())
        embed_fn = lambda x: model(x)[0]
    trainable = list(model.parameters())
    lr = A.lr_finetune if regime == "lupi_finetune" else A.lr
    head = ArcFace(A.emb, K).to(DEVICE)
    opt2 = torch.optim.AdamW(trainable + list(head.parameters()), lr=lr, weight_decay=1e-4)
    if regime == "lupi_finetune":
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=A.finetune_epochs)
    else:
        sched2 = torch.optim.lr_scheduler.OneCycleLR(opt2, lr, epochs=A.finetune_epochs,
                                                     steps_per_epoch=max(len(train_loader), 1))
    log = []
    for ep in range(A.finetune_epochs):
        model.train(); head.train()
        if regime == "lupi_finetune":
            freeze_bn_stats(model.backbone)
        tot = nb = 0
        for x, y, _, _ in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt2.zero_grad()
            loss = head(embed_fn(x), y)
            loss.backward()
            if regime == "lupi_finetune":
                torch.nn.utils.clip_grad_norm_(trainable + list(head.parameters()), max_norm=1.0)
            opt2.step()
            if regime != "lupi_finetune":
                sched2.step()
            tot += loss.item(); nb += 1
        if regime == "lupi_finetune":
            sched2.step()
        log.append(dict(epoch=ep, loss=tot / max(nb, 1)))
    acc = closed_set_acc(embed_fn, head)
    results[regime] = dict(closed_set_acc=acc, final_loss=log[-1]["loss"])
    print(f"[xr_lupi {tag}] {regime}: final_loss={log[-1]['loss']:.3f} closed_set_acc={acc:.3f}",
          flush=True)

out = dict(seed=A.seed, budget_s=A.budget_s, subjects=subjects, results=results,
          collapse_std=collapse_std)
json.dump(out, open(os.path.join(A.out, f"result_lupi_{tag}.json"), "w"), indent=1)
print(f"[xr_lupi {tag}] done", flush=True)
