"""Step 0 of the multi-person plan: look at the data before modelling.

Figures (figures/):
  mp_radars.png        same person, same walk, 77 GHz vs 60 GHz: top-down + side view
                       (3 s of points, coloured by Doppler) and the whole walking path
  mp_people.png        6 different people as the model sees them (per-frame centred,
                       1 s of frames, side view) -- body shape/motion only, no position
  mp_scenes.png        real scenes with 1..5 people walking at once, both radars,
                       top-down, 3 s of points coloured by time
  mp_scene3.gif        a real 3-person scene animated for 10 s, both radars
Top-down view: radar at the origin looking along +y (range), x = left/right.

Usage: python mp_viz.py            (needs prepared_pg_raw_{single,multi}.npz, mp_prep.py)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import mp_prep
import mp_raw
import paths

BANDS = ["77Ghz_radar", "60Ghz_radar"]
BAND_NAME = {"77Ghz_radar": "77 GHz", "60Ghz_radar": "60 GHz"}
XLIM, YLIM, ZLIM = (-4, 4), (0, 8), (-1.5, 2.5)


def rec_frames(S, r):
    """All frames (list of (n,5) arrays) and times of recording r, segments joined."""
    fr, ts = [], []
    for j in np.where(S["seg_rec"] == r)[0]:
        a, b = S["seg_off"][j], S["seg_off"][j + 1]
        for i in range(a, b):
            fr.append(S["P"][S["frame_off"][i]:S["frame_off"][i + 1]].astype(np.float32))
        ts.append(S["frame_t"][a:b])
    return fr, (np.concatenate(ts) if ts else np.zeros(0))


def find_rec(S, room, n, route, device, ids):
    m = ((S["rec_room"] == room) & (S["rec_n"] == n) & (S["rec_route"] == route)
         & (S["rec_device"] == device) & (S["rec_ids"] == ids))
    w = np.where(m)[0]
    return int(w[0]) if len(w) else None


def window_at(fr, ts, t0, dur):
    """Frames whose time lies in [t0, t0+dur)."""
    i = np.searchsorted(ts, t0); j = np.searchsorted(ts, t0 + dur)
    return fr[i:j], ts[i:j]


def busy_time(fr, ts, dur=3.0):
    """Start time of the dur-second stretch with the most points (someone is moving)."""
    cnt = np.array([len(f) for f in fr], float)
    k = max(1, int(dur * 10))
    s = np.convolve(cnt, np.ones(k), "valid")
    return ts[int(np.argmax(s))]


def topdown(ax, pts, c, cmap, vmin, vmax, title, s=6):
    ax.scatter(pts[:, 0], pts[:, 1], c=c, cmap=cmap, vmin=vmin, vmax=vmax, s=s, lw=0)
    ax.scatter([0], [0], marker="^", c="k", s=60)
    ax.set_xlim(XLIM); ax.set_ylim(YLIM); ax.set_aspect("equal")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y = range (m)"); ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)


def fig_radars(S, out):
    # a single-person recording present on both bands, with good time overlap
    best = None
    for r in range(len(S["rec_file"])):
        if S["rec_device"][r] != "77Ghz_radar" or S["rec_route"][r] != "free_route":
            continue
        r60 = find_rec(S, S["rec_room"][r], 1, "free_route", "60Ghz_radar", S["rec_ids"][r])
        if r60 is not None:
            best = (r, r60); break
    r77, r60 = best
    F = {b: rec_frames(S, r) for b, r in zip(BANDS, best)}
    fig, axs = plt.subplots(2, 3, figsize=(13, 8))
    for row, b in enumerate(BANDS):
        fr, ts = F[b]
        w, _ = window_at(fr, ts, busy_time(fr, ts), 3.0)
        pts = np.concatenate(w) if w else np.zeros((0, 5))
        allp = np.concatenate(fr[::5])
        axs[row, 0].scatter(allp[:, 0], allp[:, 1], s=1, c="0.75", lw=0)
        topdown(axs[row, 0], pts, pts[:, 3], "coolwarm", -2, 2,
                f"{BAND_NAME[b]}: top-down, 3 s (grey = whole walk)")
        axs[row, 1].scatter(pts[:, 0], pts[:, 2], c=pts[:, 3], cmap="coolwarm", vmin=-2, vmax=2, s=6, lw=0)
        axs[row, 1].set_xlim(XLIM); axs[row, 1].set_ylim(ZLIM); axs[row, 1].set_aspect("equal")
        axs[row, 1].set_title(f"{BAND_NAME[b]}: side view (x-z), same 3 s", fontsize=9)
        axs[row, 1].set_xlabel("x (m)"); axs[row, 1].set_ylabel("z = height (m)"); axs[row, 1].grid(alpha=0.3)
        npf = [len(f) for f in fr]
        axs[row, 2].hist(npf, bins=range(0, 110, 4), color="C0" if row == 0 else "C1")
        axs[row, 2].set_title(f"{BAND_NAME[b]}: points per frame (median {np.median(npf):.0f})", fontsize=9)
        axs[row, 2].set_xlabel("points in a frame")
    fig.suptitle(f"Same person ({S['rec_ids'][r77]}), same walk, two radars - colour = Doppler (m/s); "
                 "3 s picked per radar (radar clocks are not synchronised)")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def fig_people(S, out, n_people=6, seed=0):
    rng = np.random.default_rng(seed)
    recs = [r for r in range(len(S["rec_file"]))
            if S["rec_device"][r] == "77Ghz_radar" and S["rec_route"][r] == "fixed_route"]
    by_id = {}
    for r in recs:
        by_id.setdefault(S["rec_ids"][r], r)
    pick = sorted(rng.choice(sorted(by_id), n_people, replace=False))
    fig, axs = plt.subplots(2, n_people, figsize=(2.3 * n_people, 6))
    for k, pid in enumerate(pick):
        fr, ts = rec_frames(S, by_id[pid])
        t0 = busy_time(fr, ts)
        for row, dt in enumerate((0.0, 1.0)):
            w, _ = window_at(fr, ts, t0 + dt, 1.0)
            c = np.concatenate([mp_raw.resample_centre(f[:, :4], 64, rng) for f in w])
            ax = axs[row, k]
            ax.scatter(c[:, 0], c[:, 2], c=c[:, 3], cmap="coolwarm", vmin=-2, vmax=2, s=3, lw=0)
            ax.set_xlim(-2, 2); ax.set_ylim(-2, 2); ax.set_aspect("equal"); ax.grid(alpha=0.3)
            ax.set_title(f"person {pid}" + ("" if row == 0 else " (+1 s)"), fontsize=9)
            if k == 0:
                ax.set_ylabel("z centred (m)")
    fig.suptitle("Different people as the model sees them: 77 GHz, 10 frames each, "
                 "64 points/frame, centred per frame (shape + Doppler, not position)")
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)


def scene_recs(S1, SM, route="fixed_route", room="room2"):
    """One recording per N=1..5 in the same room/route, present on both bands."""
    out = {}
    for n in range(1, 6):
        S = S1 if n == 1 else SM
        for r in range(len(S["rec_file"])):
            if (S["rec_n"][r] == n and S["rec_room"][r] == room and S["rec_route"][r] == route
                    and S["rec_device"][r] == "77Ghz_radar"):
                r60 = find_rec(S, room, n, route, "60Ghz_radar", S["rec_ids"][r])
                if r60 is not None:
                    out[n] = (S, r, r60); break
    return out


def fig_scenes(S1, SM, out):
    sc = scene_recs(S1, SM)
    fig, axs = plt.subplots(2, 5, figsize=(19, 8))
    for col, n in enumerate(range(1, 6)):
        S, r77, r60 = sc[n]
        F = {b: rec_frames(S, r) for b, r in zip(BANDS, (r77, r60))}
        for row, b in enumerate(BANDS):
            t0 = busy_time(*F[b])
            w, ts = window_at(*F[b], t0, 3.0)
            pts = np.concatenate(w) if w else np.zeros((0, 5))
            tt = np.concatenate([np.full(len(f), t - t0) for f, t in zip(w, ts)]) if w else np.zeros(0)
            topdown(axs[row, col], pts, tt, "viridis", 0, 3,
                    f"{BAND_NAME[b]}: {n} {'person' if n == 1 else 'people'} "
                    f"({np.mean([len(f) for f in w]):.0f} pts/frame)")
    fig.suptitle("Real people-gait scenes, room2 fixed route, 3 s of points "
                 "(colour = time, dark = older). People are NOT labelled per point in the data.")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def gif_scene(S1, SM, out, n=3, secs=10.0, trail=1.0):
    S, r77, r60 = scene_recs(S1, SM)[n]
    F = {b: rec_frames(S, r) for b, r in zip(BANDS, (r77, r60))}
    T0 = {b: busy_time(*F[b], dur=secs) for b in BANDS}
    fig, axs = plt.subplots(1, 2, figsize=(9, 5))
    def draw(k):
        for ax, b in zip(axs, BANDS):
            tk = T0[b] + k / 10
            ax.clear()
            w, ts = window_at(*F[b], tk - trail, trail)
            pts = np.concatenate(w) if w else np.zeros((0, 5))
            age = np.concatenate([np.full(len(f), tk - t) for f, t in zip(w, ts)]) if w else np.zeros(0)
            topdown(ax, pts, -age, "viridis", -trail, 0, f"{BAND_NAME[b]}  t={k/10:4.1f}s", s=10)
        fig.suptitle(f"Real {n}-person scene ({S['rec_ids'][r77]}), last {trail:.0f} s of points")
    anim = FuncAnimation(fig, draw, frames=int(secs * 10))
    anim.save(out, writer=PillowWriter(fps=10)); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gif", action="store_true")
    a = ap.parse_args()
    S1 = mp_prep.load(paths.require(paths.PG_RAW_SINGLE, "prepared_pg_raw_single.npz (run mp_prep.py)"))
    SM = mp_prep.load(paths.require(paths.PG_RAW_MULTI, "prepared_pg_raw_multi.npz (run mp_prep.py)"))
    outs = [paths.FIGURES / f for f in ("mp_radars.png", "mp_people.png", "mp_scenes.png")]
    fig_radars(S1, outs[0]); fig_people(S1, outs[1]); fig_scenes(S1, SM, outs[2])
    if not a.no_gif:
        outs.append(paths.FIGURES / "mp_scene3.gif")
        gif_scene(S1, SM, outs[-1])
    for o in outs:
        print("->", o)


if __name__ == "__main__":
    main()
