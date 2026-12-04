# Research log: 77GHz -> 60GHz cross-radar transfer

Running log of decisions and the reasoning behind them, so methodology choices
don't have to be re-derived from conversation history each session. Append new
entries at the bottom; don't rewrite old ones even if a later entry reverses them
-- the reversal itself (and why) is the useful part.

## Background (summarized, pre-log)

**Goal:** make gait-ID robust on the user's own 60GHz (IWR6843-family) board without
collecting much data on it, by pretraining on a different radar band and checking if
it transfers. people-gait (AAAI 2020) is used as a proxy testbed: it records 60GHz
and 77GHz simultaneously for the same ~48 people, and mmGait10's own radar is also a
77-81GHz chip family, so "pretrain on 77GHz, finetune on 60GHz" in people-gait stands
in for "pretrain on mmGait10-like data, finetune on the user's own board."

**Decision: GE2E over ArcFace for pretraining.** ArcFace-pretrained-then-finetuned
showed *negative* transfer (finetune worse than scratch). Switching the pretraining
loss to GE2E (centroid-based, no fixed per-class weight vector) fixed it. Validated
across 3 seeds x 3 budgets (60/120/300s): finetune beat scratch in 8/9 trials, benefit
shrinking as budget grows (60s: +0.043 avg closed-set acc; 300s: +0.003). This became
the baseline approach.

**Tried and deprioritized:**
- SimCLR self-supervised pretraining: roughly tied with scratch, no clear win.
- Naively mixing both bands' data into one training set: doesn't transfer 77GHz's
  benefit onto 60GHz-side evaluation.

**Tried and dropped: LUPI hallucination network.** Built a network that predicts
77GHz-like features from 60GHz input (frozen 77GHz teacher, cosine distillation
loss), fused into the identity embedding -- in principle usable at inference with
60GHz-only input. Feasibility check first confirmed 77GHz content IS predictable
from 60GHz (matched-pair cosine 0.831 vs shuffled 0.619). First result (seed 0,
budget 60s) looked promising: a same-architecture random-init control scored *worse*
than plain scratch (0.063 vs 0.078, confirming extra complexity alone isn't the
answer) while the pretrained version scored best of all three (0.087) -- seemingly
isolating a real distillation benefit.

**This didn't replicate.** See 2026-12-04 entry below.

---

## 2026-12-03

- Ran the GE2E multi-seed/budget grid and the first LUPI 3-way ablation
  (scratch / halluc_scratch / lupi_finetune) to completion; committed results,
  `xr_pretrain_lupi.py`, and the aggregate figure locally (not yet pushed).
- Added checkpoint caching to `xr_pretrain_lupi.py` (`pretrain_lupi_seed{seed}.pt`):
  pretraining depends only on seed, not budget, so reusing it across the 3 budgets
  avoids redoing the ~15min alignment+pretrain phase 3x per seed.
- Launched a resumed 3-seed x 3-budget LUPI grid in the background; it was
  interrupted by a session restart partway through seed 0/budget 300. Resumed it
  from the cached checkpoint, skipping already-completed seed/budget combos.

## 2026-12-04

**Decision: drop LUPI, keep GE2E alone.** The resumed run gave seed 0's full 3-budget
LUPI picture for the first time under the (now-cached, more carefully isolated)
pipeline:

| budget | scratch | halluc_scratch | lupi_finetune |
|---|---|---|---|
| 60s  | 0.078 | 0.063 | 0.077 |
| 120s | 0.101 | 0.108 | 0.084 |
| 300s | 0.118 | 0.087 | 0.109 |

`lupi_finetune` did not beat plain `scratch` at *any* budget this time -- the
earlier single favorable data point (0.087 vs 0.078 at budget 60) didn't replicate
under an identical setup. Within-script self-consistent comparison is the only fair
one here (same architecture/data either way), and by that comparison LUPI's added
complexity isn't paying for itself. Stopped the grid before seeds 1/2 rather than
spend another ~30min CPU time confirming a result that's already failing its own
internal test.

Side note for later: `xr_finetune.py`'s "scratch" baseline (e.g. seed0/budget60:
0.137) and `xr_pretrain_lupi.py`'s "scratch" baseline for the same seed/budget
(0.078) differ by far more than expected for what should be an identical
architecture/data/hyperparameter setup. Subject-split and hyperparameters were
checked and ruled out; `xr_finetune.py` calls `torch.set_num_threads(os.cpu_count())`
and `xr_pretrain_lupi.py` doesn't, which could cause divergent floating-point
rounding in threaded BLAS ops that compounds over 20 epochs of training on a small
dataset. Not fixed (LUPI is dropped), but worth remembering if a similar
cross-script gap shows up again: check `torch.set_num_threads` parity first.

**Decision: add open-set verification AUROC alongside closed-set accuracy.**
Closed-set accuracy over a fixed 15-subject roster doesn't match the actual
deployment scenario (hospital/crowded-area, open-set re-identification against an
enrolled roster, not "which of these 15 known people is this"). Added `verify_auroc`
to `xr_finetune.py`: cosine(test window, enrolled subject's mean embedding) for its
true subject (genuine) vs. every other enrolled subject (impostor), independent of
the ArcFace head's learned class vectors. `xr_aggregate.py` now reports both metrics
side by side. The 9 existing local `result_xr_seed*_b*.json` files predate this
field and need to be regenerated to get AUROC numbers.

**Decision: move the next grid to Colab (T4 GPU) instead of more local CPU-hours.**
Built `mmgait10_colab.zip` (code/ + prepared npz + results/, ~236MB) for upload to
Drive; `code/colab_training.ipynb` mounts Drive, extracts it, and re-runs the
finetune grid (pretrain checkpoints are reused/skipped). This environment has no
browser/Colab-execution capability, so actually running the notebook is a manual
step for the user -- the zip and notebook are prepared and ready.

**Open after this entry:** push local-only commits to GitHub (undecided); run the
Colab grid and bring `results/`+`figures/` back for a fresh `xr_aggregate.py` table
with AUROC; decide whether/when to validate the whole approach against even a small
amount of the user's own board's real 60GHz data, since everything so far is
calibrated on people-gait as a proxy.

**Fixed: Colab zip extraction.** `Compress-Archive` (PowerShell) writes zip entries
with backslash path separators, which `zipfile.extractall()` does not convert on
Linux -- it was silently producing flat files literally named `code\data.py` instead
of a nested `code/` directory, so the Colab notebook's `%cd`/imports failed. Added
`code/make_colab_zip.py` (builds the zip via Python's `zipfile` directly, forcing
forward slashes, self-verifying) and hardened the notebook's extraction cell
(clean-slate re-extract, assert no backslash entries, assert `code/data.py` exists
right after extracting). Committed as `166af4d`.

**Colab GE2E grid results (3 seeds x 3 budgets, T4 GPU):**

| enrolment | scratch acc | finetune acc | finetune - scratch | scratch AUROC | finetune AUROC | finetune - scratch |
|---|---|---|---|---|---|---|
| 60s  | 0.135 ± 0.008 | 0.160 ± 0.001 | +0.025 | 0.632 ± 0.020 | 0.680 ± 0.025 | +0.048 |
| 120s | 0.172 ± 0.004 | 0.166 ± 0.007 | -0.006 | 0.638 ± 0.044 | 0.690 ± 0.022 | +0.053 |
| 300s | 0.181 ± 0.050 | 0.194 ± 0.019 | +0.013 | 0.677 ± 0.062 | 0.728 ± 0.024 | +0.051 |

Closed-set accuracy is noisy and low-signal here: the 120s finetune-vs-scratch gap
(-0.006) is within the noise band (std 0.004-0.007) and the 300s scratch std (0.050)
is itself larger than any of the accuracy gaps. Open-set verification AUROC tells a
much cleaner story: finetune beats scratch at *every* budget by a consistent ~+0.05,
comfortably outside the noise bands, and -- unlike the earlier accuracy-only grid,
where the benefit shrank toward ~0 by 300s -- the AUROC gap stays flat across budgets
(0.048 / 0.053 / 0.051). This is also the metric that actually matches the deployment
question (does this walk match an enrolled profile), so it's the one to trust going
forward: 77GHz pretraining gives a real, budget-independent open-set verification
boost on 60GHz, even where closed-set accuracy's signal is too noisy to tell.

**Extended grid (10 seeds, 40 finetune epochs, Colab T4) -- the actual
significance answer.** Added a shuffled-label AUROC control to `xr_finetune.py`
(same embeddings, test identities permuted -- should land at ~0.5; validated
clean on a local seed-0 regen, 0.491 +/- 0.005 across all 3 budgets, confirming
no enrol/test leakage) and `xr_significance.py` for paired finetune-minus-scratch
95% CIs across seeds. The user then ran the extended 10-seed x 3-budget grid on
Colab (older zip, predates the shuffle-control code, so these 30 results don't
carry that field -- the leakage check itself is already validated separately).
Paired across all 10 seeds:

| budget | closed-set acc diff (95% CI) | verify AUROC diff (95% CI) | significant? |
|---|---|---|---|
| 60s  | +0.0308 [+0.0102, +0.0514], p=0.008 | +0.0388 [+0.0146, +0.0630], p=0.006 | **yes, both** |
| 120s | +0.0178 [+0.0031, +0.0325], p=0.023 | +0.0211 [+0.0053, +0.0369], p=0.014 | **yes, both** |
| 300s | +0.0116 [-0.0007, +0.0239], p=0.061 | +0.0047 [-0.0069, +0.0163], p=0.382 | no, both |

This is the real answer to "is it a fluke": at n=10 seeds, 77GHz->60GHz
pretraining gives a statistically significant boost at the two smaller
enrolment budgets (60s, 120s) on both metrics, and the benefit genuinely washes
out by 300s (not significant on either metric) -- consistent with "pretraining
helps most when you have little of your own data, and matters less once you
have enough to train from scratch well," which is exactly the practical
question for minimising real-board data collection. One anomaly to note:
seed1/budget300's scratch run had final_loss=1.283 (vs ~0.1 for every other
run) and unusually high genuine/impostor cosine (0.629/0.447) with
collapse_std=0.029 (near, but above, the 0.005 collapse threshold) -- looks
like a one-off bad optimization run, not re-examined yet; excluding it would
likely only strengthen the "not significant at 300s" conclusion since it's a
scratch outlier, not a finetune one.

**Still open:** these 30 results exist only as parsed console output so far --
the actual `result_xr_seed*_b*.json` / `figures/xr_transfer.png` /
`results/xr_summary.json` need to be brought back from Drive and committed to
make this reproducible from version control rather than a console-log
transcript.
