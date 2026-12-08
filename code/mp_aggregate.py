"""Assemble the ablation ladder from results/runs_mp/{model,eval}_*.json.

Ladder (cumulative):
  0 baseline (x,y,z,doppler)     v0, simple tracker, per-track identity
  1 + intensity                  v1, simple, track
  2 + point flow                 v2, simple, track
  3 + sparsity augmentation      v3, simple, track
  4 + one-to-one assignment      v3, simple, assign
  5 + full tracker (split/merge/confirm)   v3, full, assign
  6 + swap repair                v3, full, assign+repair
  7 + skip split-cluster frames  v3, full, assign+repair+skip
Real-scene numbers use only recordings where every walker is a known person.
Writes results/mp_summary.json, figures/mp_ladder.png; prints markdown tables.
"""
import glob, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paths

LADDER = [("0 baseline xyz+doppler", 0, "simple", "track"),
          ("1 + intensity", 1, "simple", "track"),
          ("2 + point flow", 2, "simple", "track"),
          ("3 + sparsity aug", 3, "simple", "track"),
          ("4 + one-to-one assign", 3, "simple", "assign"),
          ("5 + full tracker", 3, "full", "assign"),
          ("6 + swap repair", 3, "full", "assign+repair"),
          ("7 + skip merged frames", 3, "full", "assign+repair+skip")]


def main():
    rows = []
    for f in glob.glob(str(paths.RUNS_MP / "eval_*.json")):
        e = json.load(open(f))
        if e.get("arch", "pointnet-tcn") != "pointnet-tcn":
            continue                      # architecture screen runs are summarised by mp_arch_screen.py
        for r in e["rows"]:
            rows.append(dict(r, tracker=e["tracker"], band=e["band"], variant=e["variant"],
                             seed=e["seed"], n_classes=e["n_classes"]))
    if not rows:
        raise SystemExit("no eval_*.json in results/runs_mp - run mp_eval.py first")
    df = pd.DataFrame(rows)
    vals = pd.DataFrame([v for v in (json.load(open(f)) for f in glob.glob(str(paths.RUNS_MP / "model_*.json")))
                         if v.get("arch", "pointnet-tcn") == "pointnet-tcn"])

    # per seed: mean over scenes, then mean +- std over seeds
    real = df[(df.kind == 2) & (df.n_known == df.n)]
    comp = df[df.kind == 1]
    summary = {}
    for band in sorted(df.band.unique()):
        n_cls = int(df[df.band == band].n_classes.iloc[0])
        lines = [f"\n### {band} ({n_cls} enrolled people; chance set_hit ~ N/{n_cls})\n",
                 "| step | val acc (1 person) | comp N=2 acc | comp N=3 acc | comp N=5 acc "
                 "| real N=2 set_hit | real N=3 | real N=4 | real N=5* | real win_hit N=3 |",
                 "|---|" + "---|" * 9]
        summary[band] = {}
        for name, v, trk, mode in LADDER:
            cell = {}
            vv = vals[(vals.band == band) & (vals.variant == v)].val_acc if len(vals) else pd.Series(dtype=float)
            cell["val"] = (vv.mean(), vv.std())
            def ms(d, col):
                s = d[(d.band == band) & (d.variant == v) & (d.tracker == trk) & (d["mode"] == mode)]
                per_seed = s.groupby("seed")[col].mean()
                return (per_seed.mean(), per_seed.std()) if len(per_seed) else (np.nan, np.nan)
            for n in (2, 3, 5):
                cell[f"comp{n}"] = ms(comp[comp.n == n], "win_acc")
            for n in (2, 3, 4, 5):
                cell[f"real{n}"] = ms(real[real.n == n], "set_hit")
            cell["realwin3"] = ms(real[real.n == 3], "win_hit")
            summary[band][name] = {k: [float(x) for x in vals_] for k, vals_ in cell.items()}
            fmt = lambda t: "-" if np.isnan(t[0]) else f"{t[0]:.3f}" + ("" if np.isnan(t[1]) else f" ± {t[1]:.3f}")
            lines.append(f"| {name} | " + " | ".join(fmt(cell[k]) for k in
                         ["val", "comp2", "comp3", "comp5", "real2", "real3", "real4", "real5", "realwin3"]) + " |")
        print("\n".join(lines))
    print("\n*N=5: only 2 fully-known recordings per band - anecdotal.")

    # route split for the final step
    last = LADDER[-1]
    fin = real[(real.variant == last[1]) & (real.tracker == last[2]) & (real["mode"] == last[3])]
    if len(fin):
        print("\nFinal step, real set_hit by route:")
        print(fin.groupby(["band", "route", "n"]).set_hit.mean().unstack().round(3).to_string())

    json.dump(summary, open(paths.RESULTS / "mp_summary.json", "w"), indent=1)
    fig, axs = plt.subplots(1, len(summary), figsize=(6 * len(summary), 4.5), squeeze=False)
    for ax, (band, steps) in zip(axs[0], summary.items()):
        for name, cell in steps.items():
            ys = [cell[f"real{n}"][0] for n in (2, 3, 4)]
            if not np.all(np.isnan(ys)):
                ax.plot([2, 3, 4], ys, marker="o", label=name)
        ax.set_title(f"{band}: real scenes, set hit-rate"); ax.set_xlabel("people in scene")
        ax.set_xticks([2, 3, 4]); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    axs[0, -1].legend(fontsize=7, loc="lower left")
    fig.tight_layout(); fig.savefig(paths.FIGURES / "mp_ladder.png", dpi=120)
    print("->", paths.RESULTS / "mp_summary.json", "\n->", paths.FIGURES / "mp_ladder.png")


if __name__ == "__main__":
    main()
