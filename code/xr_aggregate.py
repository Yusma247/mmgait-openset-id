"""Aggregate code/xr_finetune.py's results/runs_xr/result_xr_seed*_b*.json into a
table and figure: does pretraining on 77Ghz help fine-tuning on 60Ghz, at each
enrolment budget, versus training from scratch on the same people and data."""
import json, glob, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

import paths
import xr_split

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

RUNS = str(paths.RUNS_XR)
res = [json.load(open(f)) for f in sorted(glob.glob(f"{RUNS}/result_xr_seed*_b*.json"))]
if not res:
    raise SystemExit(f"no result_xr_*.json files found under {RUNS} -- run xr_finetune.py first")
BUDGETS = xr_split.BUDGETS_S
REGIMES = ["scratch", "finetune"]


def metric_vals(budget_s, regime, key):
    """key missing (older result files, pre-AUROC) -> excluded, not treated as 0."""
    vals = [r["results"][regime][key] for r in res
            if r["budget_s"] == budget_s and regime in r["results"]
            and key in r["results"][regime]]
    return np.array(vals, float)


def table_for(key, label):
    lines = [f"| enrolment | scratch {label} | finetune {label} | finetune - scratch | n seeds |",
            "|---|---|---|---|---|"]
    for b in BUDGETS:
        s, f = metric_vals(b, "scratch", key), metric_vals(b, "finetune", key)
        if len(s) == 0 and len(f) == 0:
            continue
        row = [f"{b}s ({b/60:.0f} min)",
              f"{s.mean():.3f} ± {s.std():.3f}" if len(s) else "-",
              f"{f.mean():.3f} ± {f.std():.3f}" if len(f) else "-",
              f"{(f.mean()-s.mean()):+.3f}" if len(s) and len(f) else "-",
              str(max(len(s), len(f)))]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


acc_table = table_for("closed_set_acc", "acc")
auroc_table = table_for("verify_auroc", "AUROC")
print("Closed-set accuracy (fixed 15-subject roster):")
print(acc_table)
print("\nOpen-set verification AUROC (test window vs enrolled profile, genuine vs "
      "impostor -- matches an unenrolled-walker deployment better than closed-set acc):")
print(auroc_table)

shuf = np.concatenate([metric_vals(b, r, "verify_auroc_shuffled") for b in BUDGETS for r in REGIMES])
if len(shuf):
    print(f"\nShuffled-label control AUROC (should be ~0.5 if there's no leakage): "
          f"{shuf.mean():.3f} +/- {shuf.std():.3f} (n={len(shuf)})"
          + ("  ** CHECK FOR LEAKAGE **" if abs(shuf.mean() - 0.5) > 0.03 else ""))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
cols = {"scratch": "#C44E52", "finetune": "#4C72B0"}
for ax, key, ylabel in [(axes[0], "closed_set_acc", "closed-set accuracy (60Ghz test tail)"),
                        (axes[1], "verify_auroc", "verification AUROC (60Ghz test tail)")]:
    for regime in REGIMES:
        mu = np.array([metric_vals(b, regime, key).mean() if len(metric_vals(b, regime, key)) else np.nan
                       for b in BUDGETS])
        sd = np.array([metric_vals(b, regime, key).std() if len(metric_vals(b, regime, key)) else 0
                       for b in BUDGETS])
        ax.errorbar(BUDGETS, mu, sd, marker="o", color=cols[regime], label=regime, capsize=3)
    ax.set_xlabel("enrolment budget (s)"); ax.set_ylabel(ylabel)
    ax.set_xticks(BUDGETS); ax.legend(); ax.grid(alpha=0.3)
fig.suptitle("77Ghz-pretrained fine-tune vs from-scratch on 60Ghz")
plt.tight_layout(); plt.savefig(paths.FIGURES / "xr_transfer.png", dpi=130)

summary = {str(b): {regime: {
              "acc_mean": float(metric_vals(b, regime, "closed_set_acc").mean())
                          if len(metric_vals(b, regime, "closed_set_acc")) else None,
              "acc_std": float(metric_vals(b, regime, "closed_set_acc").std())
                         if len(metric_vals(b, regime, "closed_set_acc")) else None,
              "auroc_mean": float(metric_vals(b, regime, "verify_auroc").mean())
                            if len(metric_vals(b, regime, "verify_auroc")) else None,
              "auroc_std": float(metric_vals(b, regime, "verify_auroc").std())
                           if len(metric_vals(b, regime, "verify_auroc")) else None,
              "n_seeds": int(len(metric_vals(b, regime, "closed_set_acc")))}
          for regime in REGIMES}
          for b in BUDGETS}
json.dump(dict(acc_table=acc_table, auroc_table=auroc_table, summary=summary),
         open(paths.RESULTS / "xr_summary.json", "w"), indent=1)
print("\nwrote", paths.FIGURES / "xr_transfer.png", "and", paths.RESULTS / "xr_summary.json")
