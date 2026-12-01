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


def acc(budget_s, regime):
    vals = [r["results"][regime]["closed_set_acc"] for r in res
            if r["budget_s"] == budget_s and regime in r["results"]]
    return np.array(vals, float)


lines = ["| enrolment | scratch acc | finetune acc | finetune - scratch | n seeds |",
        "|---|---|---|---|---|"]
for b in BUDGETS:
    s, f = acc(b, "scratch"), acc(b, "finetune")
    if len(s) == 0 and len(f) == 0:
        continue
    row = [f"{b}s ({b/60:.0f} min)",
          f"{s.mean():.3f} ± {s.std():.3f}" if len(s) else "-",
          f"{f.mean():.3f} ± {f.std():.3f}" if len(f) else "-",
          f"{(f.mean()-s.mean()):+.3f}" if len(s) and len(f) else "-",
          str(max(len(s), len(f)))]
    lines.append("| " + " | ".join(row) + " |")
table = "\n".join(lines)
print(table)

fig, ax = plt.subplots(figsize=(5.5, 4.4))
cols = {"scratch": "#C44E52", "finetune": "#4C72B0"}
for regime in REGIMES:
    mu = np.array([acc(b, regime).mean() if len(acc(b, regime)) else np.nan for b in BUDGETS])
    sd = np.array([acc(b, regime).std() if len(acc(b, regime)) else 0 for b in BUDGETS])
    ax.errorbar(BUDGETS, mu, sd, marker="o", color=cols[regime], label=regime, capsize=3)
ax.set_xlabel("enrolment budget (s)"); ax.set_ylabel("closed-set accuracy (60Ghz test tail)")
ax.set_xticks(BUDGETS)
ax.set_title("77Ghz-pretrained fine-tune vs from-scratch\non 60Ghz, by enrolment budget")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(paths.FIGURES / "xr_transfer.png", dpi=130)

summary = {str(b): {regime: {"mean": float(acc(b, regime).mean()) if len(acc(b, regime)) else None,
                             "std": float(acc(b, regime).std()) if len(acc(b, regime)) else None,
                             "n_seeds": int(len(acc(b, regime)))}
                    for regime in REGIMES}
          for b in BUDGETS}
json.dump(dict(table=table, summary=summary), open(paths.RESULTS / "xr_summary.json", "w"), indent=1)
print("\nwrote", paths.FIGURES / "xr_transfer.png", "and", paths.RESULTS / "xr_summary.json")
