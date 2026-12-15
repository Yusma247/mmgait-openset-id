"""Summarise the architecture screen: results/runs_mp_arch/model_*.json (mp_train.py --arch).

Same inputs (variant 1: xyz + Doppler + log intensity), same data, same epochs; only the
network changes. Ranks architectures by single-person validation accuracy (mean over seeds
and bands) and reports AUROC, size and speed. Optional: --evals also reads the
eval_*.json files in the same folder (mp_eval.py) and adds real-scene set_hit at N=2/3.
Writes results/mp_arch_screen.json and figures/mp_arch_screen.png.
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paths

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=str(paths.RUNS_MP_ARCH))
ap.add_argument("--mode", default="assign", help="eval mode used for the real-scene columns")
A = ap.parse_args()

vals = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(A.runs, "model_*.json"))])
if not len(vals):
    raise SystemExit(f"no model_*.json in {A.runs}")
vals["arch"] = vals.get("arch", "pointnet-tcn")
vals["sec_ep"] = [np.mean([e["secs"] for e in log]) for log in vals.log]

rows = []
for f in glob.glob(os.path.join(A.runs, "eval_*.json")):
    e = json.load(open(f))
    for r in e["rows"]:
        if r["kind"] == 2 and r["n_known"] == r["n"] and r["mode"] == A.mode and r["n"] in (2, 3):
            rows.append(dict(arch=e.get("arch", "pointnet-tcn"), band=e["band"], seed=e["seed"],
                             tracker=e["tracker"], n=r["n"], set_hit=r["set_hit"]))
ev = pd.DataFrame(rows)

out = []
for arch, g in vals.groupby("arch"):
    d = dict(arch=arch, runs=len(g), params_k=g.n_params.mean() / 1e3 if "n_params" in g else np.nan,
             sec_per_epoch=g.sec_ep.mean(), val_acc=g.val_acc.mean(), val_acc_std=g.val_acc.std(),
             val_auroc=g.val_auroc.mean())
    for band, gb in g.groupby("band"):
        d[f"acc_{band[:2]}"] = gb.val_acc.mean()
    if len(ev):
        for n in (2, 3):
            s = ev[(ev.arch == arch) & (ev.n == n)].groupby(["band", "seed", "tracker"]).set_hit.mean()
            d[f"real{n}_set_hit"] = s.mean() if len(s) else np.nan
    out.append(d)
res = pd.DataFrame(out).sort_values("val_acc", ascending=False)

# collapsed runs (val acc near chance) would distort the ranking - flag them
bad = vals[vals.val_acc < 0.05]
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))
if len(bad):
    print("\nWARNING: runs at chance level (check their loss curves):")
    print(bad[["arch", "band", "seed", "val_acc"]].to_string(index=False))
best, second = res.iloc[0], (res.iloc[1] if len(res) > 1 else None)
print(f"\nbest: {best.arch}  val acc {best.val_acc:.3f}")
if second is not None:
    gap = best.val_acc - second.val_acc
    noise = np.nanmax([best.val_acc_std, second.val_acc_std])
    print(f"gap to {second.arch}: {gap:+.3f} (seed std ~{noise:.3f})"
          + ("  -> within noise, treat as a tie" if gap < 2 * noise else ""))

json.dump(res.to_dict("records"), open(paths.RESULTS / "mp_arch_screen.json", "w"), indent=1, default=float)
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(res.arch[::-1], res.val_acc[::-1], xerr=res.val_acc_std[::-1].fillna(0), color="#4C72B0")
ax.set_xlabel("single-person validation accuracy (mean over seeds, bands)")
ax.set_title("Architecture screen (single-person val acc)")
fig.tight_layout(); fig.savefig(paths.FIGURES / "mp_arch_screen.png", dpi=120)
print("->", paths.RESULTS / "mp_arch_screen.json", "\n->", paths.FIGURES / "mp_arch_screen.png")
