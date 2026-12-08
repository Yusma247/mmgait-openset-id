"""Animated GIFs of real people-gait data for explaining the multi-person pipeline.

  mp_anim_crowd.gif      1 -> 5 people side by side (77 GHz), 1 s point trails
  mp_anim_tracker.gif    raw radar points (Doppler colour, static clutter grey) vs the
                         tracker's view (one colour per tracked person + path trail),
                         real 3-person scene
  mp_anim_model.gif      one tracked person highlighted in a real 2-person scene, next to
                         the 64 centred points the model actually receives for that frame
  mp_anim_crossing.gif   a real moment where two walkers merge into one cluster and the
                         tracker splits them (title turns red on split frames)
  mp_anim_truth.gif      composite 3-person scene: true person colours vs tracker colours

Usage: python mp_anim.py [--only crowd,tracker,...]
Needs prepared_pg_raw_{single,multi}.npz (mp_prep.py), results/mp_tracker_best.json.
"""
import argparse, json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

import mp_composite as C
import mp_prep
import mp_raw
import mp_tracker as T
import paths
from mp_viz import BAND_NAME, XLIM, YLIM, busy_time, rec_frames, scene_recs

FPS = 10
PALETTE = plt.get_cmap("tab10").colors


def tracker_cfg(band):
    cfg = json.load(open(paths.RESULTS / "mp_tracker_best.json"))
    return T.TrackerConfig(**cfg[band])


def room_axes(ax, title):
    ax.scatter([0], [0], marker="^", c="k", s=60, zorder=5)
    ax.set_xlim(XLIM); ax.set_ylim(YLIM); ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("x (m)"); ax.set_ylabel("range y (m)"); ax.set_title(title, fontsize=9)


class Colours:
    """Stable colour per track id, in order of first appearance."""
    def __init__(self):
        self.map = {}

    def __call__(self, tid):
        if tid not in self.map:
            self.map[tid] = PALETTE[len(self.map) % len(PALETTE)]
        return self.map[tid]


def track_segment(fr, ts, cfg, i0, i1):
    """Run the tracker on frames i0..i1; per frame: ids, n_confirmed, shared, centroids."""
    trk = T.MultiPersonTracker(cfg)
    out = []
    for i in range(i0, i1):
        ids, info = trk.step(fr[i], ts[i])
        cents = {t: fr[i][ids == t, :2].mean(0) for t in set(ids.tolist()) - {-1}}
        out.append(dict(ids=ids, n=len(info["confirmed"]), shared=info["shared"], cents=cents))
    return out


def draw_tracked(ax, fr, res, k, k0, col, trail_s=2.0, highlight=None):
    """Points of frames k-4..k coloured by track; centroid trails of the last trail_s."""
    for j in range(max(k0, k - 4), k + 1):
        p, ids = fr[j], res[j]["ids"]
        ax.scatter(p[ids < 0, 0], p[ids < 0, 1], s=4, c="0.8", lw=0)
        for t in set(ids.tolist()) - {-1}:
            m = ids == t
            c = col(t) if highlight is None else ("crimson" if t == highlight else "steelblue")
            ax.scatter(p[m, 0], p[m, 1], s=10, color=c, lw=0)
    hist = {}
    for j in range(max(k0, k - int(trail_s * FPS)), k + 1):
        for t, c in res[j]["cents"].items():
            hist.setdefault(t, []).append(c)
    for t, h in hist.items():
        h = np.array(h)
        c = col(t) if highlight is None else ("crimson" if t == highlight else "steelblue")
        ax.plot(h[:, 0], h[:, 1], "-", color=c, lw=1.5, alpha=0.8)


def anim_crowd(S1, SM, out, band="77Ghz_radar", secs=10.0):
    sc = scene_recs(S1, SM)
    F = {}
    for n in range(1, 6):
        S, r77, r60 = sc[n]
        fr, ts = rec_frames(S, r77 if band == "77Ghz_radar" else r60)
        F[n] = (fr, ts, busy_time(fr, ts, dur=secs))
    fig, axs = plt.subplots(1, 5, figsize=(18, 4.4))

    def draw(k):
        for ax, n in zip(axs, range(1, 6)):
            ax.clear()
            fr, ts, t0 = F[n]
            tk = t0 + k / FPS
            i, j = np.searchsorted(ts, tk - 1.0), np.searchsorted(ts, tk)
            if j > i:
                p = np.concatenate(fr[i:j])
                age = np.concatenate([np.full(len(f), tk - t) for f, t in zip(fr[i:j], ts[i:j])])
                ax.scatter(p[:, 0], p[:, 1], c=-age, cmap="viridis", vmin=-1, vmax=0, s=8, lw=0)
            room_axes(ax, f"{n} {'person' if n == 1 else 'people'}"
                          f" - {np.mean([len(f) for f in fr[i:j]]) if j > i else 0:.0f} pts/frame")
        fig.suptitle(f"Real people-gait, {BAND_NAME[band]}: the room fills up, each person gets fewer points "
                     f"(last 1 s of points, bright = newest)   t = {k / FPS:4.1f} s")
    FuncAnimation(fig, draw, frames=int(secs * FPS)).save(out, writer=PillowWriter(fps=FPS), dpi=70)
    plt.close(fig)


def anim_tracker(S1, SM, out, band="77Ghz_radar", n=3, secs=12.0, warm=5.0):
    S, r77, r60 = scene_recs(S1, SM)[n]
    fr, ts = rec_frames(S, r77 if band == "77Ghz_radar" else r60)
    t0 = busy_time(fr, ts, dur=secs)
    i0, k0, i1 = np.searchsorted(ts, t0 - warm), np.searchsorted(ts, t0), np.searchsorted(ts, t0 + secs)
    res = track_segment(fr, ts, tracker_cfg(band), i0, i1)
    fr, ts = fr[i0:i1], ts[i0:i1]
    k0 -= i0
    col = Colours()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))

    def draw(k):
        k = k0 + k
        for ax in axs:
            ax.clear()
        for j in range(max(k0, k - 4), k + 1):
            p = fr[j]
            st = p[:, 3] == 0
            axs[0].scatter(p[st, 0], p[st, 1], s=10, c="0.6", marker="x", lw=0.8)
            axs[0].scatter(p[~st, 0], p[~st, 1], s=10, c=p[~st, 3], cmap="coolwarm", vmin=-2, vmax=2, lw=0)
        room_axes(axs[0], "What the radar gives: points (colour = Doppler, grey x = static clutter)")
        draw_tracked(axs[1], fr, res, k, k0, col)
        room_axes(axs[1], f"What the tracker makes of it: tracked people = {res[k]['n']} (truth: {n})")
        fig.suptitle(f"Real {n}-person scene ({S['rec_ids'][r77]}), {BAND_NAME[band]}, last 0.5 s of points"
                     f"   t = {ts[k] - ts[k0]:4.1f} s")
    FuncAnimation(fig, draw, frames=i1 - i0 - k0).save(out, writer=PillowWriter(fps=FPS), dpi=70)
    plt.close(fig)


def anim_model(S1, SM, out, band="77Ghz_radar", n=2, secs=9.0, warm=5.0):
    S, r77, r60 = scene_recs(S1, SM)[n]
    fr, ts = rec_frames(S, r77 if band == "77Ghz_radar" else r60)
    t0 = busy_time(fr, ts, dur=secs)
    i0, k0, i1 = np.searchsorted(ts, t0 - warm), np.searchsorted(ts, t0), np.searchsorted(ts, t0 + secs)
    res = track_segment(fr, ts, tracker_cfg(band), i0, i1)
    fr, ts = fr[i0:i1], ts[i0:i1]
    k0 -= i0
    cnt = {}
    for r in res[k0:]:
        for t in set(r["ids"].tolist()) - {-1}:
            cnt[t] = cnt.get(t, 0) + 1
    focus = max(cnt, key=cnt.get)
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw=dict(width_ratios=[1.3, 1]))

    def draw(k):
        k = k0 + k
        for ax in axs:
            ax.clear()
        draw_tracked(axs[0], fr, res, k, k0, None, highlight=focus)
        room_axes(axs[0], "Scene: the highlighted person (red) is fed to the model")
        m = res[k]["ids"] == focus
        if m.sum():
            c = mp_raw.resample_centre(fr[k][m, :4], 64, rng)
            axs[1].scatter(c[:, 0], c[:, 2], c=c[:, 3], cmap="coolwarm", vmin=-1.5, vmax=1.5, s=25, lw=0)
            note = f"{m.sum()} real points -> 64"
        else:
            note = "no points this frame (missed)"
        axs[1].set_xlim(-2, 2); axs[1].set_ylim(-2, 2); axs[1].set_aspect("equal"); axs[1].grid(alpha=0.3)
        axs[1].set_xlabel("x centred (m)"); axs[1].set_ylabel("height centred (m)")
        fnum = (k - k0) % 30 + 1
        axs[1].set_title(f"Model input, side view: frame {fnum:2d}/30 of a 3 s window\n"
                         f"({note}; centred, colour = Doppler)", fontsize=9)
        fig.suptitle(f"Real {n}-person scene, {BAND_NAME[band]}: from tracked person to model input"
                     f"   t = {ts[k] - ts[k0]:4.1f} s")
    FuncAnimation(fig, draw, frames=i1 - i0 - k0).save(out, writer=PillowWriter(fps=FPS), dpi=70)
    plt.close(fig)


def anim_crossing(SM, out, band="77Ghz_radar", before=4.0, after=5.0, warm=5.0, max_recs=40):
    """Find a real 2-3-person moment where the tracker splits one cluster in >= 3 of 5 frames."""
    cfg = tracker_cfg(band)
    recs = [r for r in range(len(SM["rec_file"])) if SM["rec_n"][r] in (2, 3) and SM["rec_device"][r] == band]
    found = None
    for r in recs[:max_recs]:
        fr, ts = rec_frames(SM, r)
        res = track_segment(fr, ts, cfg, 0, len(fr))
        sh = np.array([len(x["shared"]) >= 2 for x in res])
        run = np.convolve(sh, np.ones(5), "valid") >= 3
        hits = np.where(run)[0]
        hits = hits[(ts[hits] - ts[0] > warm + before) & (ts[-1] - ts[hits] > after)]
        if len(hits):
            found = (r, fr, ts, int(hits[0])); break
    if found is None:
        print("no split episode found in the first", max_recs, "recordings"); return False
    r, fr, ts, h = found
    tc = ts[h]
    i0, k0, i1 = (np.searchsorted(ts, tc - before - warm), np.searchsorted(ts, tc - before),
                  np.searchsorted(ts, tc + after))
    res = track_segment(fr, ts, cfg, i0, i1)
    fr, ts = fr[i0:i1], ts[i0:i1]
    k0 -= i0
    col = Colours()
    fig, ax = plt.subplots(figsize=(6.5, 6))

    def draw(k):
        k = k0 + k
        ax.clear()
        draw_tracked(ax, fr, res, k, k0, col)
        split = len(res[k]["shared"]) >= 2
        room_axes(ax, "")
        ax.set_title("SPLIT: two people in one cluster -> divided by predicted positions" if split
                     else "people in separate clusters", fontsize=10, color="red" if split else "black")
        fig.suptitle(f"Real {SM['rec_n'][r]}-person scene ({SM['rec_ids'][r]}), {BAND_NAME[band]}   "
                     f"t = {ts[k] - ts[k0]:4.1f} s", fontsize=10)
    FuncAnimation(fig, draw, frames=i1 - i0 - k0).save(out, writer=PillowWriter(fps=FPS), dpi=70)
    plt.close(fig)
    return True


def anim_truth(S1, out, band="77Ghz_radar", n=3, secs=12.0, warm=5.0, seed=3):
    rng = np.random.default_rng(seed)
    recs = C.pick_people(S1, band, "room2", n, rng)
    nf = int((secs + warm) * FPS)
    fr, ts, lab = C.make_composite(S1, recs, nf, rng, cap=C.POINT_CAP[band])
    res = track_segment(fr, ts, tracker_cfg(band), 0, len(fr))
    k0 = int(warm * FPS)
    people = sorted(set(np.concatenate(lab).tolist()))
    pc = {p: PALETTE[i] for i, p in enumerate(people)}
    col = Colours()
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4))

    def draw(k):
        k = k0 + k
        for ax in axs:
            ax.clear()
        for j in range(max(k0, k - 4), k + 1):
            for p in people:
                m = lab[j] == p
                axs[0].scatter(fr[j][m, 0], fr[j][m, 1], s=10, color=pc[p], lw=0)
        room_axes(axs[0], "Ground truth: colour = which person the point came from")
        for p in people:
            axs[0].scatter([], [], color=pc[p], label=f"person {p:03d}")
        axs[0].legend(fontsize=7, loc="upper right")
        draw_tracked(axs[1], fr, res, k, k0, col)
        room_axes(axs[1], f"Tracker: colour = track ({res[k]['n']} tracked, truth {n})")
        fig.suptitle(f"Composite scene: {n} real single-person walks overlaid (exact labels), "
                     f"{BAND_NAME[band]}   t = {(k - k0) / FPS:4.1f} s")
    FuncAnimation(fig, draw, frames=len(fr) - k0).save(out, writer=PillowWriter(fps=FPS), dpi=70)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="crowd,tracker,model,crossing,truth")
    ap.add_argument("--band", default="77Ghz_radar", choices=["77Ghz_radar", "60Ghz_radar"])
    a = ap.parse_args()
    S1 = mp_prep.load(paths.require(paths.PG_RAW_SINGLE, "prepared_pg_raw_single.npz (run mp_prep.py)"))
    SM = mp_prep.load(paths.require(paths.PG_RAW_MULTI, "prepared_pg_raw_multi.npz (run mp_prep.py)"))
    suffix = "" if a.band == "77Ghz_radar" else "_60"
    jobs = dict(crowd=lambda o: anim_crowd(S1, SM, o, a.band),
                tracker=lambda o: anim_tracker(S1, SM, o, a.band),
                model=lambda o: anim_model(S1, SM, o, a.band),
                crossing=lambda o: anim_crossing(SM, o, a.band),
                truth=lambda o: anim_truth(S1, o, a.band))
    for name in a.only.split(","):
        o = paths.FIGURES / f"mp_anim_{name}{suffix}.gif"
        if jobs[name](o) is not False:
            print("->", o, f"({o.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
