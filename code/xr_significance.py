"""Is the finetune-vs-scratch gap in code/xr_finetune.py's results real or noise?

Pure arithmetic on the already-written results/runs_xr/result_xr_seed*_b*.json --
no training, meant to run locally after bringing a grid back from Colab. For each
budget, pairs finetune/scratch by seed (same seed = same subject split, same
checkpoint) and reports the mean paired difference with a 95% CI (normal
approximation -- fine for n>=5ish, treat as indicative only below that) for both
closed-set accuracy and verify_auroc. Also reports the shuffled-label AUROC
control's mean (should be ~0.5; xr_aggregate.py already flags this, repeated here
since it's the control the significance numbers below are conditioned on being
clean).
"""
import glob
import json

import numpy as np
import scipy.stats as st

import paths
import xr_split

RUNS = str(paths.RUNS_XR)
res = [json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/result_xr_seed*_b*.json"))]
if not res:
    raise SystemExit(f"no result_xr_*.json files found under {RUNS} -- run xr_finetune.py first")


def paired_diff(budget_s, key):
    by_seed = {}
    for r in res:
        if r["budget_s"] != budget_s:
            continue
        if "scratch" not in r["results"] or "finetune" not in r["results"]:
            continue
        if key not in r["results"]["scratch"] or key not in r["results"]["finetune"]:
            continue
        by_seed[r["seed"]] = r["results"]["finetune"][key] - r["results"]["scratch"][key]
    return np.array(list(by_seed.values()), float)


def report(budget_s, key, label):
    d = paired_diff(budget_s, key)
    n = len(d)
    if n == 0:
        print(f"  {label}: no paired seeds")
        return
    mean, sd = d.mean(), d.std(ddof=1) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        se = sd / np.sqrt(n)
        lo, hi = st.t.interval(0.95, n - 1, loc=mean, scale=se)
        t_stat, p = st.ttest_1samp(d, 0.0)
        sig = "outside 0 -- looks real" if lo > 0 or hi < 0 else "includes 0 -- not significant yet"
        print(f"  {label}: mean diff {mean:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] (n={n}, p={p:.3f}) -- {sig}")
    else:
        print(f"  {label}: mean diff {mean:+.4f} (n={n}, can't compute a CI with <2 seeds)")


print("Paired finetune-minus-scratch differences (same seed = same split):")
for b in xr_split.BUDGETS_S:
    print(f"\n{b}s budget:")
    report(b, "closed_set_acc", "closed-set acc")
    report(b, "verify_auroc", "verify AUROC ")

shuf = np.array([r["results"][regime]["verify_auroc_shuffled"]
                  for r in res for regime in ("scratch", "finetune")
                  if regime in r["results"] and "verify_auroc_shuffled" in r["results"][regime]])
if len(shuf):
    print(f"\nShuffled-label control AUROC: {shuf.mean():.3f} +/- {shuf.std():.3f} (n={len(shuf)}) "
          f"-- should be ~0.5" + ("  ** CHECK FOR LEAKAGE **" if abs(shuf.mean() - 0.5) > 0.03 else ", looks clean"))
else:
    print("\nNo verify_auroc_shuffled field found -- these results predate the shuffle control "
          "(re-run xr_finetune.py to get it).")
