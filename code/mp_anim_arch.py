"""Explain the network with the project's own data.

  figures/mp_anim_arch.gif      one real 3 s window of one person walking alone, followed through the network:
        1 input        the 64 points of the frame (side view, centred; filled = real points, hollow = repeats)
        2 PointNet     the same points, sized by how many of the 128 feature channels each point wins in the max-pool
        3 temporal     the 128 per-frame features over time (rows = channels, columns = frames) and the 15 frames
                       one temporal-conv output can see (dilations 1,2,4)
        4 embedding    cosine similarity of the final embedding to the people the model knows
  figures/mp_arch_changes.png   what changing the architecture actually does, computed on the same data:
        (a) receptive field of the temporal conv for different dilations
        (b) EdgeConv: the k nearest neighbours of one point, and how many are exact repeated copies
        (c) parameter count of every architecture option

Pass --model with a model trained on Colab for meaningful panel 2-4; the default is a 3-epoch local smoke
model, so the panels are labelled "demo weights" (the mechanics are real, the learned meaning is not).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

import mp_data as M
import paths
from model import ARCHS, build_net


def pick_window(T, classes, band, rng):
    """A validation window of a known person with plenty of real points."""
    tr = np.where((T["trk_band"] == band) & (T["trk_kind"] == 0) & (T["trk_split"] == 1)
                  & np.isin(T["trk_label"], classes))[0]
    win = M.build_windows(T, tr, step=M.NSTEPS)
    good = [w for w in win if T["cnt"][w[1]:w[1] + M.NSTEPS].mean() >= 22]
    return good[int(rng.integers(len(good)))] if good else win[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(paths.RUNS_MP / "model_77Ghz_radar_v1_s0_ex8.pt"))
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    ck = torch.load(a.model, map_location="cpu")
    arch = ck.get("arch", "pointnet-tcn")
    net = build_net(arch, emb_dim=ck["emb"], cin=ck["cin"]); net.load_state_dict(ck["net"]); net.eval()
    W = torch.nn.functional.normalize(ck["W"], dim=1)
    classes = list(ck["classes"])
    T = M.load(a.tracks)
    rng = np.random.default_rng(a.seed)
    k, s = pick_window(T, classes, ck["band"], rng)
    person = int(T["trk_label"][k])

    F = M.Frames(T, torch.device("cpu"))
    x, c = F.gather(np.array([s]))
    inp = M.prepare(x, c, ck["variant"], train=False)                     # (1,30,64,C)
    cnt = c[0].numpy()
    with torch.no_grad():
        flat = inp.reshape(30, 64, -1)
        h = net.frame.net(flat.transpose(1, 2)) if hasattr(net.frame, "net") else None   # (30,128,64)
        feats = net(inp)                                                                  # (1,128)
        frame_f = net.frame(flat)                                                         # (30,128)
        win_counts = torch.zeros(30, 64)
        if h is not None:
            arg = h.argmax(2)                                                             # winning point per channel
            for t in range(30):
                win_counts[t] = torch.bincount(arg[t], minlength=64).float()
        sim = (feats @ W.T)[0].numpy()
    pts = inp[0, :, :, :4].numpy()
    xs, zs, dop = pts[..., 0], pts[..., 2], pts[..., 3]
    heat = frame_f.numpy().T
    heat = (heat - heat.mean(1, keepdims=True)) / (heat.std(1, keepdims=True) + 1e-6)
    heat = heat[:48]
    order = np.argsort(-sim)[:8]
    names = [f"person {classes[i]}" for i in order]
    true_i = classes.index(person) if person in classes else -1
    cols = ["tab:green" if i == true_i else "tab:gray" for i in order]
    wm = "DEMO WEIGHTS (3 epochs): mechanics are real, learned meaning is not" if "ex8" in a.model else "trained model"

    fig, axs = plt.subplots(1, 4, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1.25, 1.1]))
    fig.suptitle(f"One real 3 s window, person {person}, {ck['band']}  |  {wm}", fontsize=10)

    def draw(f):
        for ax in axs:
            ax.clear()
        t = min(f, 29)
        real = np.arange(64) < cnt[t]
        ax = axs[0]
        ax.scatter(xs[t][real], zs[t][real], c=dop[t][real], cmap="coolwarm", vmin=-1.5, vmax=1.5, s=40)
        ax.scatter(xs[t][~real], zs[t][~real], facecolors="none", edgecolors="k", s=40, lw=0.6)
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("x centred (m)"); ax.set_ylabel("height centred (m)")
        ax.set_title(f"1. Input: frame {t + 1}/30\n{cnt[t]} real points (filled) padded to 64 (hollow)", fontsize=9)
        ax = axs[1]
        wc = win_counts[t].numpy()
        ax.scatter(xs[t], zs[t], s=15 + 18 * wc, c="tab:orange", alpha=0.65, edgecolors="k", lw=0.4)
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlabel("x centred (m)")
        ax.set_title("2. PointNet: max over points\nbig dot = wins many of the 128 channels", fontsize=9)
        ax = axs[2]
        shown = heat.copy(); shown[:, t + 1:] = np.nan
        ax.imshow(shown, aspect="auto", cmap="viridis", vmin=-2, vmax=2, interpolation="nearest")
        lo, hi = max(0, t - 7), min(29, t + 7)
        ax.axvspan(lo - 0.5, hi + 0.5, color="red", alpha=0.15)
        ax.set_xlim(-0.5, 29.5)
        ax.set_xlabel("frame (0.1 s each)"); ax.set_ylabel("feature channel (first 48 of 128)")
        ax.set_title("3. Temporal conv: one output sees\n15 frames (red); three layers, dilations 1,2,4", fontsize=9)
        ax = axs[3]
        if f >= 29:
            ax.barh(range(8), sim[order][::-1], color=cols[::-1])
            ax.set_yticks(range(8)); ax.set_yticklabels(names[::-1], fontsize=8)
            ax.set_xlabel("cosine similarity to each known person")
            ax.set_title("4. Embedding -> nearest person\n(green = the true person)", fontsize=9)
        else:
            ax.text(0.5, 0.5, "the embedding is computed once\nall 30 frames are in:\nmean + max over time,\nthen a small MLP,\nthen length-normalised",
                    ha="center", va="center", fontsize=10, transform=ax.transAxes)
            ax.axis("off"); ax.set_title("4. Embedding", fontsize=9)
        fig.subplots_adjust(left=0.05, right=0.985, top=0.80, bottom=0.14, wspace=0.32)

    out = paths.FIGURES / "mp_anim_arch.gif"
    FuncAnimation(fig, draw, frames=list(range(30)) + [29] * 8).save(out, writer=PillowWriter(fps=5), dpi=60)
    plt.close(fig)
    print("->", out)

    # ---------------- what changing the architecture changes -------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    ax = axs[0]
    configs = {"dilations (1,1,1)": (1, 1, 1), "(1,2,4)  <- current": (1, 2, 4), "(1,2,4,8)": (1, 2, 4, 8)}
    for i, (name, dl) in enumerate(configs.items()):
        rf = 1 + 2 * sum(dl)                       # kernel 3: each layer adds 2*dilation
        ax.barh(i, rf, color="tab:red" if "current" in name else "tab:blue")
        ax.text(rf + 0.3, i, f"{rf} frames = {rf / 10:.1f} s", va="center", fontsize=9)
    ax.axvline(30, color="k", ls="--", lw=1); ax.text(30, -0.6, "whole window (30)", ha="right", fontsize=8)
    ax.set_yticks(range(len(configs))); ax.set_yticklabels(list(configs), fontsize=9)
    ax.set_xlim(0, 36); ax.set_xlabel("frames one temporal-conv output can see")
    ax.set_title("(a) Dilations set how far back in time the net sees\n(kernel 3: each layer adds 2 x dilation)", fontsize=9)

    ax = axs[1]
    ok_ = [t for t in range(30) if np.abs(pts[t][:cnt[t]]).max() < 1.2] or list(range(30))
    t0 = int(min(ok_, key=lambda t: abs(cnt[t] - 20)))      # a typical frame (about 20 real points)
    P = pts[t0][:, [0, 2]]
    real = np.arange(64) < cnt[t0]
    ax.scatter(P[real, 0], P[real, 1], c="tab:blue", s=40, label="real point")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    ax.scatter(P[~real, 0], P[~real, 1], facecolors="none", edgecolors="k", s=60, lw=0.7, label="repeated copy")
    d = np.linalg.norm(P[:, None] - P[None], axis=2)
    i0 = int(np.where(real)[0][0])
    nb = np.argsort(d[i0])[1:9]
    n_dup = int((d[i0][nb] < 1e-6).sum())
    for j in nb:
        ax.plot(*zip(P[i0], P[j]), c="tab:red", lw=1)
    ax.scatter(*P[i0], c="gold", s=130, edgecolors="k", zorder=5, label="chosen point")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("x centred (m)"); ax.set_ylabel("height centred (m)")
    ax.set_title(f"(b) EdgeConv: the 8 nearest neighbours of one point\n{n_dup} of 8 are exact copies; frame has {cnt[t0]} real points of 64", fontsize=9)

    ax = axs[2]
    sizes = {}
    for arch_name in ARCHS:
        if arch_name == "custom":
            continue
        sizes[arch_name] = sum(p.numel() for p in build_net(arch_name, ck["emb"], ck["cin"]).parameters())
    names_ = list(sizes)
    ax.barh(range(len(names_)), [sizes[n] / 1e3 for n in names_],
            color=["tab:red" if n == "pointnet-tcn" else "tab:blue" for n in names_])
    ax.set_yticks(range(len(names_))); ax.set_yticklabels(names_, fontsize=8)
    for i, n in enumerate(names_):
        ax.text(sizes[n] / 1e3 + 4, i, f"{sizes[n] / 1e3:.0f}k", va="center", fontsize=8)
    ax.set_xlabel("parameters (thousands)")
    ax.set_title("(c) Size of each architecture option (red = current)", fontsize=9)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.82, bottom=0.14, wspace=0.55)
    out2 = paths.FIGURES / "mp_arch_changes.png"
    fig.savefig(out2, dpi=110); plt.close(fig)
    print("->", out2)


if __name__ == "__main__":
    main()
