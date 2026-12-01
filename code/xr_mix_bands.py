"""Does training on BOTH bands' enrolment data (same subjects, same time budget --
since people-gait's two radars record simultaneously, this is "free" extra data, not
more collection time) beat training on either band alone? Trains GaitNet+ArcFace from
scratch on the concatenation of each subject's 60Ghz AND 77Ghz enrolment windows, then
evaluates separately on each band's own test tail -- directly comparable to the
single-band "scratch" numbers from xr_finetune.py.

Writes: results/runs_xr/result_mix_seed{seed}_b{budget_s}.json
"""
import argparse, json, os, time
import numpy as np
import torch

import data as D_
import paths
import xr_split
from model import GaitNet, ArcFace

P = argparse.ArgumentParser()
P.add_argument("--npz", default=str(paths.PG_PREPARED))
P.add_argument("--ckpt", required=True, help="any pretrain_seed{seed}.pt, used only for its subject list")
P.add_argument("--out", default=str(paths.RUNS_XR))
P.add_argument("--seed", type=int, default=0)
P.add_argument("--budget-s", type=int, required=True, choices=xr_split.BUDGETS_S)
P.add_argument("--epochs", type=int, default=20)
P.add_argument("--batch", type=int, default=16)
P.add_argument("--lr", type=float, default=2e-3)
P.add_argument("--emb", type=int, default=128)
A = P.parse_args()

torch.set_num_threads(os.cpu_count() or 2)
os.makedirs(A.out, exist_ok=True)
tag = f"seed{A.seed}_b{A.budget_s}"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[xr_mix_bands {tag}] device: {DEVICE}", flush=True)

paths.require(A.npz, "prepared_peoplegait_64pts.npz (run pg_prep.py first)")
paths.require(A.ckpt, "a pretrain checkpoint (only its subject list is used)")
D = D_.load(A.npz)
ckpt = torch.load(A.ckpt, map_location="cpu")
subjects = ckpt["finetune_subjects"]
lmap = {s: i for i, s in enumerate(subjects)}
K = len(subjects)

enrol_mixed, test60_all, test77_all = [], [], []
touched_enrol, touched_test = set(), set()
for s in subjects:
    ew60, tw60 = xr_split.enrol_test_windows(D, s, A.budget_s, device="60Ghz_radar")
    ew77, tw77 = xr_split.enrol_test_windows(D, s, A.budget_s, device="77Ghz_radar")
    enrol_mixed += [ew60, ew77]
    test60_all.append(tw60); test77_all.append(tw77)
    for t, start in np.concatenate([ew60, ew77], 0):
        touched_enrol.update((int(t), f) for f in range(start, start + D_.NSTEPS))
    for t, start in np.concatenate([tw60, tw77], 0):
        touched_test.update((int(t), f) for f in range(start, start + D_.NSTEPS))
overlap = touched_enrol & touched_test
assert not overlap, f"enrolment/test windows overlap at {len(overlap)} frames -- leakage"

enrol_win = np.concatenate(enrol_mixed, 0)
test60_win = np.concatenate(test60_all, 0)
test77_win = np.concatenate(test77_all, 0)
print(f"[xr_mix_bands {tag}] {K} subjects, {len(enrol_win)} mixed enrolment windows "
      f"(both bands), {len(test60_win)} 60Ghz test windows, {len(test77_win)} 77Ghz test "
      f"windows, no enrol/test overlap", flush=True)

train_loader = torch.utils.data.DataLoader(
    D_.WindowSet(D, enrol_win, lmap, train=True), batch_size=A.batch, shuffle=True, drop_last=False)
test60_loader = torch.utils.data.DataLoader(D_.WindowSet(D, test60_win, lmap, train=False), batch_size=64)
test77_loader = torch.utils.data.DataLoader(D_.WindowSet(D, test77_win, lmap, train=False), batch_size=64)


@torch.no_grad()
def closed_set_acc(net, head, loader):
    net.eval()
    correct = total = 0
    for x, y, _, _ in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = head.cosine(net(x)).argmax(1)
        correct += (pred == y).sum().item(); total += len(y)
    return correct / max(total, 1)


torch.manual_seed(A.seed); np.random.seed(A.seed)
net = GaitNet(emb_dim=A.emb).to(DEVICE)
head = ArcFace(A.emb, K).to(DEVICE)
opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, epochs=A.epochs,
                                            steps_per_epoch=max(len(train_loader), 1))

log = []
for ep in range(A.epochs):
    net.train(); head.train(); t0 = time.time(); tot = nb = 0
    for x, y, _, _ in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = head(net(x), y)
        loss.backward(); opt.step(); sched.step()
        tot += loss.item(); nb += 1
    log.append(dict(epoch=ep, loss=tot / max(nb, 1)))

acc60 = closed_set_acc(net, head, test60_loader)
acc77 = closed_set_acc(net, head, test77_loader)
print(f"[xr_mix_bands {tag}] mixed-train: final_loss={log[-1]['loss']:.3f} "
      f"acc_on_60Ghz={acc60:.3f} acc_on_77Ghz={acc77:.3f}", flush=True)

out = dict(seed=A.seed, budget_s=A.budget_s, subjects=subjects,
          n_enrol_windows=int(len(enrol_win)), acc_on_60Ghz=acc60, acc_on_77Ghz=acc77,
          train_log=log)
json.dump(out, open(os.path.join(A.out, f"result_mix_{tag}.json"), "w"), indent=1)
print(f"[xr_mix_bands {tag}] done", flush=True)
