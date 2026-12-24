"""Train the identity model for the multi-person pipeline: GaitNet + ArcFace on all
single-person people of one radar band, using the tracker's person-frames
(prepared_pg_tracks_full.npz, kind 0, split train). Validation = the last 15% of every
recording (split val), never used for training.

Writes results/runs_mp/model_<band>_v<variant>_s<seed>.pt  (+ .json with val metrics)
GPU strongly recommended (Colab); --max-batches makes a quick CPU smoke test possible.
"""
import argparse, json, os, time

import numpy as np
import torch

import calib
import mp_data as M
import paths
from model import ArcFace, ARCHS, build_net

ap = argparse.ArgumentParser()
ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
ap.add_argument("--suffix", default="", help="appended to the run name, e.g. _np128 when --tracks is a "
                "different build of the same band (otherwise the run would overwrite / be skipped as the default one)")
ap.add_argument("--band", choices=["77Ghz_radar", "60Ghz_radar", "fused"], required=True)
ap.add_argument("--variant", type=int, choices=sorted(M.CHANNELS), required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--emb", type=int, default=128)
ap.add_argument("--arch", choices=ARCHS, default="pointnet-tcn")
ap.add_argument("--margin-warmup", type=float, default=0.0,
                help="ramp the ArcFace margin from 0 to its full value over this many epochs (0 = off)")
ap.add_argument("--loss", choices=["arcface", "cosface", "softmax"], default="arcface",
                help="arcface = angular margin 0.25; cosface = cosine margin 0.2; softmax = cosine classifier, no margin")
ap.add_argument("--val-subset", type=int, default=400, help="windows used for the cheap per-epoch validation")
ap.add_argument("--stall-epoch", type=int, default=8, help="from this epoch on, val acc < 0.08 counts as STALLED")
ap.add_argument("--abort-on-stall", action="store_true", help="stop the run (and save it, verdict=stalled) when STALLED")
ap.add_argument("--hold-room", choices=["room1", "room2"], default=None,
                help="cross-room test: hold out the recordings, in this room, of the people recorded in "
                     "BOTH rooms from training/validation and test on them at the end")
ap.add_argument("--hold-route", choices=["fixed_route", "free_route"], default=None,
                help="single-person test on a DIFFERENT recording: for everyone with a recording on both routes, the "
                     "whole recording(s) on this route are held out (validation) and the model trains on the other "
                     "route only; people with one route train on everything (instead of the last-15%% split)")
ap.add_argument("--exclude-people", type=int, default=0,
                help="leave K people out of training entirely (strangers for mp_open.py's unknown-person test)")
ap.add_argument("--wd", type=float, default=1e-4, help="AdamW weight decay (try 5e-2 against overfitting)")
ap.add_argument("--label-smooth", type=float, default=0.0, help="label smoothing (try 0.1 against overfitting)")
ap.add_argument("--ckpt-dir", default=None,
                help="save a checkpoint after every epoch here (e.g. on Drive) and resume from it if the run was cut off")
ap.add_argument("--train-step", type=int, default=10,
                help="hop between training windows in frames (10 = the default; 2 = five times more distinct, "
                     "overlapping windows; an epoch keeps the same number of batches, drawn at random)")
ap.add_argument("--pseudo", default=None, help="extra training windows from group recordings (mp_pseudo.py)")
ap.add_argument("--max-batches", type=int, default=0, help="per epoch, 0 = all (smoke tests)")
ap.add_argument("--out", default=str(paths.RUNS_MP))
A = ap.parse_args()

tag = f"{A.band}_v{A.variant}_s{A.seed}" + ("" if A.arch == "pointnet-tcn" else f"_{A.arch}") + (f"_hold-{A.hold_room}" if A.hold_room else "") + (f"_hold-{A.hold_route.split('_')[0]}" if A.hold_route else "") + (f"_mw{A.margin_warmup:g}" if A.margin_warmup > 0 else "") + ("" if A.loss == "arcface" else f"_{A.loss}") + (f"_ex{A.exclude_people}" if A.exclude_people else "") + (f"_wd{A.wd:g}" if A.wd != 1e-4 else "") + (f"_ls{A.label_smooth:g}" if A.label_smooth else "") + (f"_st{A.train_step}" if A.train_step != 10 else "") + (f"_ep{A.epochs}" if A.epochs != 20 else "") + ("_pl" if A.pseudo else "") + A.suffix
torch.manual_seed(A.seed); np.random.seed(A.seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(A.out, exist_ok=True)
print(f"[mp_train {tag}] device {dev}", flush=True)

T = M.load(paths.require(A.tracks, "prepared_pg_tracks_full.npz (run mp_scenes.py)"))
is_band = T["trk_band"] == A.band
tr_tracks = np.where(is_band & (T["trk_kind"] == 0) & (T["trk_split"] == 0))[0]
va_tracks = np.where(is_band & (T["trk_kind"] == 0) & (T["trk_split"] == 1))[0]
cross_tracks = np.zeros(0, np.int64)
if A.hold_room:
    rm = np.array([str(x) for x in T["scene_room"]])[T["trk_scene"]]
    k_all = np.where(is_band & (T["trk_kind"] == 0))[0]
    lab_all = T["trk_label"]
    shared = sorted(set(lab_all[k_all][rm[k_all] == "room1"].tolist()) & set(lab_all[k_all][rm[k_all] == "room2"].tolist()))
    cross_tracks = k_all[(rm[k_all] == A.hold_room) & np.isin(lab_all[k_all], shared)]
    tr_tracks = np.setdiff1d(tr_tracks, cross_tracks); va_tracks = np.setdiff1d(va_tracks, cross_tracks)
    print(f"[mp_train {tag}] cross-room: {len(shared)} people recorded in both rooms; their {A.hold_room} "
          f"recordings ({len(cross_tracks)} tracks) are held out of training", flush=True)
assert not (A.hold_room and A.hold_route), "--hold-room and --hold-route are separate tests"
if A.hold_route:
    k_all = np.where(is_band & (T["trk_kind"] == 0))[0]
    rt = np.array([str(x) for x in T["scene_route"]])[T["trk_scene"][k_all]]
    lab = T["trk_label"][k_all]
    both = sorted(set(lab[rt == A.hold_route].tolist()) & set(lab[rt != A.hold_route].tolist()))
    held = (rt == A.hold_route) & np.isin(lab, both)
    tr_tracks, va_tracks = k_all[~held], k_all[held]
    print(f"[mp_train {tag}] held-out recordings: {len(both)} people walked both routes; their {A.hold_route} "
          f"recordings are the validation set, training uses the other route only", flush=True)
if A.exclude_people:
    _people = sorted(set(T["trk_label"][tr_tracks].tolist()))
    _gone = set(np.random.default_rng(123).choice(_people, A.exclude_people, replace=False).tolist())
    tr_tracks = tr_tracks[~np.isin(T["trk_label"][tr_tracks], list(_gone))]
    va_tracks = va_tracks[~np.isin(T["trk_label"][va_tracks], list(_gone))]
    print(f"[mp_train {tag}] {len(_gone)} people left out of training (strangers): {sorted(_gone)}", flush=True)
classes = sorted(set(T["trk_label"][tr_tracks].tolist()))
cmap = {c: i for i, c in enumerate(classes)}
tr_win = M.build_windows(T, tr_tracks, step=A.train_step)
n_base = len(M.build_windows(T, tr_tracks)) if A.train_step != M.STEP else len(tr_win)
va_win = M.build_windows(T, va_tracks, step=M.NSTEPS)
va_win = va_win[np.isin(T["trk_label"][va_win[:, 0]], classes)]
y_tr = np.array([cmap[v] for v in M.window_labels(T, tr_win)])
y_va_ = np.array([cmap[v] for v in M.window_labels(T, va_win)])
if A.pseudo:
    _p = np.load(A.pseudo)
    assert str(_p["band"]) == A.band, "pseudo-labels were made for the other radar"
    _ok = np.isin(_p["label"], classes)
    tr_win = np.concatenate([tr_win, _p["win"][_ok]])
    y_tr = np.concatenate([y_tr, [cmap[int(v)] for v in _p["label"][_ok]]]).astype(np.int64)
    n_base += int(_ok.sum())
    print(f"[mp_train {tag}] + {int(_ok.sum())} pseudo-labelled windows from group recordings", flush=True)
cr_win = M.build_windows(T, cross_tracks, step=M.NSTEPS) if len(cross_tracks) else np.zeros((0, 2), np.int64)
cr_win = cr_win[np.isin(T["trk_label"][cr_win[:, 0]], classes)]
y_cr = np.array([cmap[v] for v in M.window_labels(T, cr_win)])
print(f"[mp_train {tag}] {len(classes)} people, {len(tr_win)} train / {len(va_win)} val"
      + (f" / {len(cr_win)} cross-room windows" if A.hold_room else " windows"), flush=True)

# only the single-person frames are needed here; they come first in the file
k0 = np.where(T["trk_kind"] == 0)[0]
assert (np.diff(k0) == 1).all() and k0[0] == 0, "expected single-person tracks first"
end = len(T["X"]) if A.pseudo else int(T["trk_off"][k0[-1] + 1])
F = M.Frames(dict(X=T["X"][:end], cnt=T["cnt"][:end]), dev)
gen = torch.Generator(device=dev); gen.manual_seed(A.seed)
net = build_net(A.arch, emb_dim=A.emb, cin=M.CHANNELS[A.variant]).to(dev)
head = ArcFace(A.emb, len(classes)).to(dev)
if A.loss == "softmax":
    head.margin = 0.0
elif A.loss == "cosface":
    head.mode, head.margin = "cos", 0.2
head.smooth = A.label_smooth
base_margin = head.margin
params = list(net.parameters()) + list(head.parameters())
opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=A.wd)
nb = min(len(tr_win), n_base) // A.batch      # same epoch length however dense the window set is
if A.max_batches:
    nb = min(nb, A.max_batches)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, epochs=A.epochs, steps_per_epoch=max(nb, 1))
y_tr_t = torch.as_tensor(y_tr, device=dev)


@torch.no_grad()
def embed(win, bs=256):
    net.eval()
    out = []
    for i in range(0, len(win), bs):
        x, c = F.gather(win[i:i + bs, 1])
        out.append(net(M.prepare(x, c, A.variant, train=False)).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, A.emb), np.float32)


def evaluate(win=None, y=None):
    win = va_win if win is None else win
    y_va = y_va_ if y is None else y
    z = embed(win)
    W = torch.nn.functional.normalize(head.W.detach().cpu(), dim=1).numpy()
    cos = z @ W.T
    acc = float((cos.argmax(1) == y_va).mean())
    gen_s = cos[np.arange(len(y_va)), y_va]
    mask = np.ones_like(cos, bool); mask[np.arange(len(y_va)), y_va] = False
    return acc, float(calib.auroc(gen_s, cos[mask]))


@torch.no_grad()
def quick_eval():
    """Cheap per-epoch check on a fixed subset of the validation windows: accuracy and
    ||mean embedding|| (close to 1 = every window gets nearly the same embedding = collapse)."""
    z = embed(va_win[vsub])
    W = torch.nn.functional.normalize(head.W.detach().cpu(), dim=1).numpy()
    return float(((z @ W.T).argmax(1) == y_va_[vsub]).mean()), float(np.linalg.norm(z.mean(0)))


vsub = np.random.default_rng(0).choice(len(va_win), min(A.val_subset, len(va_win)), replace=False)
chance = 1.0 / len(classes)
log, notes, best_val, since_best, aborted = [], [], 0.0, 0, False
start_ep = 0
ckpt_path = os.path.join(A.ckpt_dir, f"ckpt_{tag}.pt") if A.ckpt_dir else None
if ckpt_path and os.path.exists(ckpt_path):
    ck_ = torch.load(ckpt_path, map_location=dev)
    net.load_state_dict(ck_["net"]); head.load_state_dict(ck_["head"]); opt.load_state_dict(ck_["opt"])
    sched.load_state_dict(ck_["sched"])
    start_ep, log, notes, best_val, since_best = ck_["epoch"], ck_["log"], ck_["notes"], ck_["best_val"], ck_["since_best"]
    if "rng_np" in ck_:                  # checkpoints from older code have no random states
        r_ = ck_["rng_np"]; np.random.set_state((r_[0], np.array(r_[1], np.uint32), r_[2], r_[3], r_[4]))
        gen.set_state(ck_["rng_gen"].cpu())                # generator states are CPU byte tensors
        torch.set_rng_state(ck_["rng_torch"].cpu())
        if dev.type == "cuda" and ck_["rng_cuda"]:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck_["rng_cuda"]])
    print(f"[mp_train {tag}] resuming from epoch {start_ep} (checkpoint {ckpt_path})", flush=True)
for ep in range(start_ep, A.epochs):
    net.train(); head.train()
    perm = np.random.permutation(len(tr_win))
    t0 = time.time(); tot = corr = seen = 0; gn = 0.0
    for b in range(nb):
        sel = perm[b * A.batch:(b + 1) * A.batch]
        x, c = F.gather(tr_win[sel, 1])
        inp = M.prepare(x, c, A.variant, train=True, gen=gen)
        if A.margin_warmup > 0:
            head.margin = base_margin * min(1.0, (ep * nb + b + 1) / (A.margin_warmup * nb))
        z = net(inp)
        loss = head(z, y_tr_t[sel])
        opt.zero_grad(); loss.backward()
        gn += float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step()
        tot += loss.item()
        with torch.no_grad():
            corr += int((head.cosine(z).argmax(1) == y_tr_t[sel]).sum()); seen += len(sel)
    tr_acc = corr / max(seen, 1)
    q_acc, collapse = quick_eval()
    full = ep % 5 == 4 or ep == A.epochs - 1
    acc, auroc = evaluate() if full else (float("nan"),) * 2
    since_best = 0 if q_acc > best_val + 0.03 else since_best + 1
    best_val = max(best_val, q_acc)
    msgs = []
    if ep == 4 and q_acc < 0.06:
        msgs.append(f"SLOW START: val {q_acc:.2f} at epoch 4 (healthy runs are >= 0.2); may stall")
    if ep >= A.stall_epoch and q_acc < max(0.08, 4 * chance):
        msgs.append(f"STALLED: val {q_acc:.2f} is near chance ({chance:.2f}) at epoch {ep}, train {tr_acc:.2f}"
                    + (f", embeddings collapsed (|mean z|={collapse:.2f})" if collapse > 0.9 else ""))
    if ep >= 5 and tr_acc - q_acc > 0.35 and since_best >= 3:
        msgs.append(f"OVERFIT: train {tr_acc:.2f} vs val {q_acc:.2f}, val has not improved for {since_best} epochs")
    if ep >= A.epochs // 2 and tr_acc < 0.3:
        msgs.append(f"UNDERFIT: train acc only {tr_acc:.2f} in the second half of training")
    notes += [(ep, m) for m in msgs]
    log.append(dict(epoch=ep, loss=tot / max(nb, 1), train_acc=tr_acc, val_acc=acc if full else q_acc,
                    val_auroc=auroc, val_subset_acc=q_acc, collapse=collapse, grad=gn / max(nb, 1),
                    secs=time.time() - t0))
    print(f"[mp_train {tag}] ep{ep:02d} loss {tot/max(nb,1):.3f} | train {tr_acc:.2f} val {q_acc:.2f} "
          f"gap {tr_acc - q_acc:+.2f} | |mean z| {collapse:.2f} grad {gn/max(nb,1):.2f} | "
          + (f"FULL val_acc {acc:.3f} auroc {auroc:.3f} | " if full else "") + f"({time.time()-t0:.0f}s)", flush=True)
    for m in msgs:
        print(f"[mp_train {tag}]   !! {m}", flush=True)
    if ckpt_path:
        os.makedirs(A.ckpt_dir, exist_ok=True)
        st = np.random.get_state()
        torch.save(dict(net=net.state_dict(), head=head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, log=log, notes=notes, best_val=best_val, since_best=since_best,
                        # random states, so a resumed run follows the same path as an uninterrupted one
                        # (numpy state as plain lists: loads with torch.load(weights_only=True))
                        rng_np=[st[0], st[1].tolist(), int(st[2]), int(st[3]), float(st[4])],
                        rng_gen=gen.get_state(), rng_torch=torch.get_rng_state(),
                        rng_cuda=torch.cuda.get_rng_state_all() if dev.type == "cuda" else []), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)
    if A.abort_on_stall and any(m.startswith("STALLED") for m in msgs):
        aborted = True
        print(f"[mp_train {tag}] aborting: stalled", flush=True)
        break
if aborted:
    acc, auroc = evaluate()
    log[-1].update(val_acc=acc, val_auroc=auroc)
last = {m.split(":")[0] for e, m in notes if e >= len(log) - 3}
verdict = ("short" if len(log) <= A.stall_epoch and not aborted else
           "stalled" if "STALLED" in last or log[-1]["val_acc"] < max(0.08, 4 * chance)
           or (log[-1]["val_acc"] < 0.3 and log[-1]["collapse"] > 0.9) else
           "overfit" if "OVERFIT" in last or log[-1]["train_acc"] - log[-1]["val_acc"] > 0.35 else
           "underfit" if "UNDERFIT" in last else "healthy")
advice = dict(short=f"only {len(log)} epochs ran (need > {A.stall_epoch} to judge); not a real verdict, run the full 20",
              healthy="train and val agree and val is well above chance",
              stalled="optimisation stuck: try --margin-warmup 4, a lower --lr, or --loss softmax/cosface",
              overfit="val lags far behind train: more augmentation / dropout / weight decay, fewer epochs, track-level averaging",
              underfit="train acc stays low: lr too low, model too small, or augmentation too strong")
print(f"[mp_train {tag}] VERDICT: {verdict.upper()} - {advice[verdict]}", flush=True)

cross = dict(zip(("cross_acc", "cross_auroc"), evaluate(cr_win, y_cr))) if len(cr_win) else {}
if cross:
    print(f"[mp_train {tag}] cross-room ({A.hold_room} held out): acc {cross['cross_acc']:.3f} auroc {cross['cross_auroc']:.3f} "
          f"on {len(cr_win)} windows (same-recording val acc {log[-1]['val_acc']:.3f})", flush=True)
res = dict(band=A.band, variant=A.variant, seed=A.seed, arch=A.arch,
           n_params=sum(p.numel() for p in net.parameters()), classes=classes, n_train=len(tr_win),
           n_val=len(va_win), val_acc=log[-1]["val_acc"], val_auroc=log[-1]["val_auroc"],
           log=log, args=vars(A), n_cross=len(cr_win), verdict=verdict, aborted=aborted, **cross)
torch.save(dict(net=net.cpu().state_dict(), W=head.W.detach().cpu(), classes=classes,
                variant=A.variant, cin=M.CHANNELS[A.variant], emb=A.emb, arch=A.arch, band=A.band, seed=A.seed,
                hold_route=A.hold_route),
           os.path.join(A.out, f"model_{tag}.pt"))
json.dump(res, open(os.path.join(A.out, f"model_{tag}.json"), "w"), indent=1)
if ckpt_path and os.path.exists(ckpt_path):
    os.remove(ckpt_path)                 # run finished: the checkpoint is no longer needed
print(f"[mp_train {tag}] done: val_acc {res['val_acc']:.3f} val_auroc {res['val_auroc']:.3f}", flush=True)
