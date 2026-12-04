"""Fine-tune (from a 77Ghz-pretrained checkpoint) vs train-from-scratch on people-gait's
60Ghz_radar data, for a given enrolment budget, and compare closed-set accuracy on the
reserved test tail. See xr_pretrain.py and xr_split.py for the protocol.

Writes: results/runs_xr/result_xr_seed{seed}_b{budget_s}.json
"""
import argparse, json, os, time
import numpy as np
import torch

import calib
import data as D_
import paths
import xr_split
from model import GaitNet, ArcFace

P = argparse.ArgumentParser()
P.add_argument("--npz", default=str(paths.PG_PREPARED))
P.add_argument("--ckpt", required=True, help="pretrain_seed{seed}.pt from xr_pretrain.py")
P.add_argument("--out", default=str(paths.RUNS_XR))
P.add_argument("--seed", type=int, default=0)
P.add_argument("--budget-s", type=int, required=True, choices=xr_split.BUDGETS_S)
P.add_argument("--device", default="60Ghz_radar", choices=["60Ghz_radar", "77Ghz_radar"],
               help="which band to draw enrolment/test data from. Default is the real "
                    "cross-radar comparison (60Ghz); 77Ghz_radar is a same-radar/new-people "
                    "control to check whether poor finetune results are about the radar "
                    "band or just about transferring to unseen identities in general.")
P.add_argument("--epochs", type=int, default=20)
P.add_argument("--batch", type=int, default=16)
P.add_argument("--lr", type=float, default=2e-3)
P.add_argument("--lr-finetune", type=float, default=None,
               help="peak LR for the finetune regime; defaults to --lr / 10. A pretrained, "
                    "BatchNorm-heavy backbone is far more fragile to OneCycleLR's early high-LR "
                    "ramp than a random init, so reusing --lr as-is stalls optimisation (observed: "
                    "finetune loss frozen near chance regardless of enrolment budget).")
P.add_argument("--emb", type=int, default=128)
P.add_argument("--regime", choices=["scratch", "finetune", "both"], default="both")
P.add_argument("--freeze-backbone", action="store_true",
               help="finetune regime only: freeze the pretrained backbone entirely and "
                    "train just the ArcFace head on top (a linear-probe diagnostic for "
                    "whether backbone co-adaptation itself is what collapses).")
P.add_argument("--symmetric-recipe", action="store_true",
               help="finetune regime only: use the IDENTICAL training recipe as scratch "
                    "(same --lr, OneCycleLR with warmup, un-frozen BatchNorm) instead of the "
                    "conservative lr/10 + no-warmup + frozen-BN recipe. The conservative "
                    "recipe was needed to work around an earlier collapsed pretrain "
                    "checkpoint; with a healthy checkpoint it may just be handicapping "
                    "finetune relative to scratch rather than protecting it.")
P.add_argument("--workers", type=int, default=0 if os.name == "nt" else 2)
A = P.parse_args()
if os.name == "nt" and A.workers:
    print("[warn] --workers ignored on Windows; using 0", flush=True)
    A.workers = 0
if A.lr_finetune is None:
    A.lr_finetune = A.lr / 10

torch.set_num_threads(os.cpu_count() or 2)
os.makedirs(A.out, exist_ok=True)
tag = f"seed{A.seed}_b{A.budget_s}" + ("" if A.device == "60Ghz_radar" else f"_{A.device}")
TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[xr_finetune {tag}] device: {TORCH_DEVICE}", flush=True)

paths.require(A.npz, "prepared_peoplegait_64pts.npz (run pg_prep.py first)")
paths.require(A.ckpt, "a pretrain checkpoint (run xr_pretrain.py first)")
D = D_.load(A.npz)
ckpt = torch.load(A.ckpt, map_location="cpu")
assert ckpt["seed"] == A.seed, \
    f"--seed {A.seed} doesn't match the checkpoint's pretrain seed {ckpt['seed']}"
subjects = ckpt["finetune_subjects"]
lmap = {s: i for i, s in enumerate(subjects)}
K = len(subjects)

enrol_all, test_all = [], []
touched_enrol, touched_test = set(), set()
for s in subjects:
    ew, tw = xr_split.enrol_test_windows(D, s, A.budget_s, device=A.device)
    enrol_all.append(ew); test_all.append(tw)
    for t, start in ew:
        touched_enrol.update((int(t), f) for f in range(start, start + D_.NSTEPS))
    for t, start in tw:
        touched_test.update((int(t), f) for f in range(start, start + D_.NSTEPS))
overlap = touched_enrol & touched_test
assert not overlap, f"enrolment/test windows overlap at {len(overlap)} frames -- leakage"

enrol_win = np.concatenate(enrol_all, 0)
test_win = np.concatenate(test_all, 0)
print(f"[xr_finetune {tag}] {K} subjects, {len(enrol_win)} enrolment windows, "
      f"{len(test_win)} test windows, no enrol/test overlap", flush=True)

train_loader = torch.utils.data.DataLoader(
    D_.WindowSet(D, enrol_win, lmap, train=True), batch_size=A.batch, shuffle=True,
    num_workers=A.workers, drop_last=False)
test_loader = torch.utils.data.DataLoader(
    D_.WindowSet(D, test_win, lmap, train=False), batch_size=64, shuffle=False,
    num_workers=A.workers)
enrol_loader_eval = torch.utils.data.DataLoader(
    D_.WindowSet(D, enrol_win, lmap, train=False), batch_size=64, shuffle=False,
    num_workers=A.workers)


def make_net(regime, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = GaitNet(emb_dim=A.emb)
    if regime == "finetune":
        net.load_state_dict(ckpt["net"])
    return net.to(TORCH_DEVICE), ArcFace(A.emb, K).to(TORCH_DEVICE)


def freeze_bn_stats(net):
    """Keep BatchNorm running stats fixed at their pretrained (77Ghz) values instead of
    letting them drift towards 60Ghz batch statistics -- otherwise the running stats and
    the (also pretrained) affine params fall out of sync over many steps, which tracks with
    the collapse observed at larger enrolment budgets (more steps/epoch -> more drift)."""
    for m in net.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


@torch.no_grad()
def closed_set_acc(net, head):
    net.eval()
    correct = total = 0
    for x, y, _, _ in test_loader:
        x, y = x.to(TORCH_DEVICE), y.to(TORCH_DEVICE)
        pred = head.cosine(net(x)).argmax(1)
        correct += (pred == y).sum().item(); total += len(y)
    return correct / max(total, 1)


@torch.no_grad()
def embed_all(net, loader):
    net.eval()
    embs, labs = [], []
    for x, y, _, _ in loader:
        embs.append(net(x.to(TORCH_DEVICE)).cpu().numpy())
        labs.append(y.numpy())
    return np.concatenate(embs), np.concatenate(labs)


def verify_auroc_from_embeddings(enrol_emb, enrol_lab, test_emb, test_lab):
    proto = np.zeros((K, A.emb), dtype=np.float64)
    for c in range(K):
        v = enrol_emb[enrol_lab == c].mean(0)
        proto[c] = v / (np.linalg.norm(v) + 1e-9)
    sim = test_emb @ proto.T  # (n_test, K)
    genuine = sim[np.arange(len(test_lab)), test_lab]
    mask = np.ones_like(sim, dtype=bool)
    mask[np.arange(len(test_lab)), test_lab] = False
    impostor = sim[mask]
    return calib.auroc(genuine, impostor), float(genuine.mean()), float(impostor.mean())


def verify_auroc(net, seed):
    """Open-set style verification AUROC: cosine(test window, enrolled subject's mean
    embedding) for its true subject (genuine) vs every other enrolled subject (impostor).
    Independent of the ArcFace head's learned class vectors -- matches the actual
    deployment question ("does this walk match this enrolled person's profile?") rather
    than closed-set argmax over a fixed roster.

    Also returns a shuffled-label control: same embeddings, but test labels randomly
    permuted before scoring. This should land at ~0.5 regardless of how good the
    embedding is -- if it doesn't, something is leaking true identity into the metric
    computation itself (e.g. enrol/test windows that aren't actually independent),
    independent of whether pretraining helps."""
    enrol_emb, enrol_lab = embed_all(net, enrol_loader_eval)
    test_emb, test_lab = embed_all(net, test_loader)
    real = verify_auroc_from_embeddings(enrol_emb, enrol_lab, test_emb, test_lab)
    shuf_lab = np.random.default_rng(seed).permutation(test_lab)
    shuffled_auroc, _, _ = verify_auroc_from_embeddings(enrol_emb, enrol_lab, test_emb, shuf_lab)
    return real + (shuffled_auroc,)


results = {}
regimes = ["scratch", "finetune"] if A.regime == "both" else [A.regime]
for regime in regimes:
    net, head = make_net(regime, A.seed)
    lr = A.lr_finetune if regime == "finetune" else A.lr
    if regime == "finetune" and A.freeze_backbone:
        for p in net.parameters():
            p.requires_grad_(False)
        trainable = list(head.parameters())
    else:
        trainable = list(net.parameters()) + list(head.parameters())
    if regime == "finetune" and A.symmetric_recipe:
        lr = A.lr
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    if regime == "finetune" and not A.symmetric_recipe:
        # No warmup: OneCycleLR's ramp to a peak LR tears up pretrained BatchNorm-heavy
        # weights before annealing kicks in (observed: finetune loss frozen near chance
        # regardless of enrolment budget). Start at --lr-finetune and decay from there.
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=A.epochs)
    else:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs=A.epochs,
                                                    steps_per_epoch=max(len(train_loader), 1))
    log = []
    for ep in range(A.epochs):
        net.train(); head.train()
        if regime == "finetune" and not A.symmetric_recipe:
            freeze_bn_stats(net)
        t0 = time.time(); tot = nb = 0
        for x, y, _, _ in train_loader:
            x, y = x.to(TORCH_DEVICE), y.to(TORCH_DEVICE)
            opt.zero_grad()
            loss = head(net(x), y)
            loss.backward()
            if regime == "finetune" and not A.symmetric_recipe:
                # The finetune loss sometimes dives into a collapsed floor within a few
                # epochs at larger budgets (not at 60s) while scratch learns the same data
                # fine -- consistent with a single outlier batch producing an oversized
                # gradient that a pretrained, already-structured embedding space can't
                # absorb the way a random init can. Clip it.
                torch.nn.utils.clip_grad_norm_(
                    list(net.parameters()) + list(head.parameters()), max_norm=1.0)
            opt.step()
            if regime != "finetune" or A.symmetric_recipe:
                sched.step()
            tot += loss.item(); nb += 1
        if regime == "finetune" and not A.symmetric_recipe:
            sched.step()
        log.append(dict(epoch=ep, loss=tot / max(nb, 1)))
    acc = closed_set_acc(net, head)
    auroc_val, genuine_mean, impostor_mean, auroc_shuffled = verify_auroc(net, A.seed)
    with torch.no_grad():
        x0, _, _, _ = next(iter(test_loader))
        collapse_std = net(x0.to(TORCH_DEVICE)).std(0).mean().item()
    results[regime] = dict(closed_set_acc=acc, verify_auroc=auroc_val,
                           verify_auroc_shuffled=auroc_shuffled,
                           genuine_cos_mean=genuine_mean, impostor_cos_mean=impostor_mean,
                           final_loss=log[-1]["loss"], train_log=log, collapse_std=collapse_std)
    leak_flag = "LEAKAGE SUSPECTED" if abs(auroc_shuffled - 0.5) > 0.05 else "ok"
    print(f"[xr_finetune {tag}] {regime}: final_loss={log[-1]['loss']:.3f} "
          f"closed_set_acc={acc:.3f} verify_auroc={auroc_val:.3f} "
          f"(genuine cos {genuine_mean:.3f} vs impostor cos {impostor_mean:.3f}) "
          f"shuffled_auroc={auroc_shuffled:.3f} ({leak_flag}) "
          f"collapse_std={collapse_std:.6f} "
          f"({'LOOKS COLLAPSED' if collapse_std < 0.005 else 'ok'})", flush=True)

out = dict(seed=A.seed, budget_s=A.budget_s, subjects=subjects,
          n_enrol_windows=int(len(enrol_win)), n_test_windows=int(len(test_win)),
          results=results)
json.dump(out, open(os.path.join(A.out, f"result_xr_{tag}.json"), "w"), indent=1)
print(f"[xr_finetune {tag}] done", flush=True)
