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

## 2026-12-07

**Multi-person: switched to the real people-gait recordings.** people-gait has
real recordings with 2-5 people walking at once (`room*/<N>/...`, the filename
lists who). We had only ever used `N=1`. Audit of all 424 raw files
(`code/mp_audit.py`, `results/mp_audit_summary.json`):

- Files are clean: all readable, filename id count == N, `# Obj` matches,
  ~0% glitch points, 10 Hz on both radars, every recording on both radars
  (except 2 single-person files).
- 65 of the 2-4-person recordings contain only people who also have
  single-person data (2-person 338 min, 3-person 98 min, 4-person 87 min);
  N=5 has only 2 such recordings (15 min) -> anecdotal only. 17 multi-person
  walkers never appear alone (usable as open-set unknowns).
- 77 GHz saturates at 64 points/frame: ~21 points per person alone, ~13 at N=5.
- Per-frame DBSCAN counts the right number of people in only 15-73% of frames;
  at N=5 it under-counts (merges people) in 83% of frames.
- Only 2-10 multi-person recordings per seed contain just people from the
  15-person held-out group of the cross-radar split -> the real-scene test needs
  a model enrolled on all 48 people (train on single-person sessions, test on
  the separate multi-person sessions).
- Two small flaws in `pg_prep.py` (left unchanged so earlier results stay
  reproducible; fixed in the new `mp_raw.py`): (1) most files start with a short
  burst (median 0.3 s, max 3 s) before the frame counter resets, and sorting by
  frame number moves it to the end of the track (inside the test tail);
  (2) the radar sometimes runs with nothing detected for up to 386 s, and
  dropping empty frames lets a window join moments minutes apart. Both affect
  < 1% of windows by estimate.
- A centred single-person frame has ~1.2 m x/y spread -- it includes clutter and
  multipath, not just the body. In multi-person scenes the model only sees the
  tracker's cluster, so the new pipeline trains on the tracker's person-frames too.

**Literature (2026-12-07):** the best single-radar systems pair a classical
tracker with the identity model and let identity help the tracker. Pegoraro &
Rossi 2021 (IEEE Access; same group as this dataset's open-set paper): DBSCAN on
x-y, Kalman, track confirmation 10/30, per-track identity smoothing +
one-to-one assignment -> 91.6% for 3 people among 8 in an unseen room; on
people-gait single-person data (from their PDF) fixed route 83-92%, free route
only 64-70% (mmGaitNet 45%). HDNet 2022: point flow + frame sampling +
Transformer, 96.5% on people-gait single-person; notes that DBSCAN separation
"introduces recognition error". Consensus limit: ~3 people per radar.
Plan with an 8-step ablation ladder:
`docs/superpowers/plans/2026-12-07-multiperson-real-data.md`.

**Tracker tuning (local, `mp_tune_tracker.py`).** The full tracker (confirmation,
cluster split, merge) beats the simple one (DBSCAN + Kalman + Hungarian) by a
wide margin. The simple tracker turns every ghost into a track: right count in
only 2-28% of frames, even for one person. Best settings differ per radar (60 GHz
has about 2x the points), saved in `results/mp_tracker_best.json`:

| radar | 1 person: count==1 | real N=2 | N=3 | N=4 | N=5 | composite purity N=2/3/5 |
|---|---|---|---|---|---|---|
| 77 GHz | 0.90 | 0.87 | 0.77 | 0.57 | 0.24 | .87/.93/.86 |
| 60 GHz | 0.87 | 0.69 | 0.78 | 0.42 | 0.19 | .98/.91/.79 |

(count==N = share of frames with exactly N confirmed tracks). N>=4 is mostly
under-counted, in line with the literature.

## 2026-12: training fixes, error analysis, test-time evidence

**Stalls.** Plain ArcFace sometimes froze at loss ~4.4 with all embeddings identical (|mean z| ~0.99). Margin warm-up,
CosFace and softmax all escape it; CosFace/softmax beat warm-up on all four configs compared (single seed). CosFace
is now the recipe. The mp_train verdict can label a stalled run "healthy" (val ~0.2); read val accuracy too.

**Overfitting.** Train ~0.99 vs val ~0.55 with variant 1. Variant 4 (augmentation without point flow): val +0.05
(77 GHz) and +0.07 (60 GHz), gap halved. Denser training windows: no effect. Single seed per cell.

**Error analysis (77 GHz variant 1 model, `mp_error_analysis.py`).** 84% of wrongly named composite tracks were
clean tracks the network misnamed, 16% mixed tracks. Window accuracy rises from 0.09 (<8 points per frame) to 0.59
(>=30). Weighted/median/confidence averaging: all within about 0.02 of the plain mean.

**Accumulating evidence over time (`mp_inference.py`, no training).** Name tracks one-to-one per 30 s, then take the
most voted identities over a longer span. Real scenes, 48 identities, true N, mean over N=2..5: set recall 0.571
(30 s), 0.583 (60 s), 0.640 (120 s), 0.765 (whole recording, median 6 min). With a 10-person gallery: 0.80 -> 0.91.
Wrong-set control (another scene's people) stays near chance. Composites are short, so long spans add nothing there.

**Unknown N does not work yet.** Counting concurrent tracks gives the right N in most 2-person spans only; for N=4
and N=5 almost never (the tracker under-counts). Numbers quoted with "true N" must say so.

**Tracker tuning check.** Choosing the config on even recordings and scoring on odd ones (and the reverse) picks the
same config, scores within 0.01: tuning is not fitted to particular recordings (count-based score only).

**Pseudo-labels (`mp_pseudo.py`, not yet trained on the GPU).** Naming composite tracks among only the people present
is right 90% of the time (95% for the most confident half). Optimistic: composites reuse walks from the training
sessions and have no occlusion. Real labels are taken from even scenes only; odd scenes are the test set.
Baseline on odd scenes to beat: 0.557 (30 s), 0.736 (whole recording).

## 2026-12-18: gait or session, counting, two-radar fusion

**Pseudo-labels (7f, GPU): no gain.** Odd scenes, N=2-4: 77 GHz 0.646 -> 0.632 (30 s), 0.799 -> 0.733 (whole
recording); 60 GHz worse everywhere; composites worse on both. The 77 GHz N=5 jump rests on 2 groups. Dropped.
Also: v4 CosFace (+0.05 solo) is no better than v1 ArcFace in real groups.

**Gait or session (`mp_session_tests.py`, 77 GHz v1).** Frame order: solo window accuracy 0.50 as recorded, 0.25 with
the 30 frames shuffled, 0.05 with one frame frozen (chance 0.02); real-group 120 s recall (N=2-4) 0.70 / 0.52 / 0.11.
The model uses the walking motion, not only static appearance. Time gap between enrolment and group recording:
recall 0.79 (< 1 h), 0.67 (1-6 h), 0.55 (6-24 h); the same 6 people seen near and far: 0.69 vs 0.55. Session-specific
cues carry part of the accuracy; results are same-session identification.

**Counting from identity evidence (`mp_count_evidence.py`).** Name all tracks per 30 s, count identities with >= 0.45 x
the top identity's votes over 120 s (threshold tuned on even scenes, reported on odd). Recall without N: 0.453
(track count) -> 0.594 (with true N: 0.625). Right N: 0.18 -> 0.32.

**GM-PHD counter (`mp_phd.py`): worse.** Right-count share, N=2-5 mean: 0.61 (current tracker) vs 0.35 (77 GHz), 0.56 vs
0.23 (60 GHz). Width-based cluster splitting never triggers. Dropped.

**Two-radar fusion (`mp_fusion.py`).** The radars share a clock and face each other ~7.5 m apart (rotation ~-173 deg);
one rigid transform per room aligns them to ~0.2 m (median). Fused points per person-frame: 18 -> 37. Right-count
share on real recordings, N=2/3/4/5: 77 GHz alone 0.88/0.75/0.50/0.19, fused 0.82/0.91/0.91/0.88 (60 GHz tracker
settings, not tuned for fusion). Biggest gain found so far; identity on fused data needs retraining (GPU).

**Cross-room test (8c, Colab, variant 1 ArcFace, 3 seeds).** The 7 people recorded in both rooms have one room's
recordings removed from training and are tested there (single 3 s windows, 48 identities, chance ~0.021):

| radar | held out | cross-room acc | AUROC | same-recording val acc |
|---|---|---|---|---|
| 77 GHz | room1 | 0.032 | 0.63-0.64 | 0.422 |
| 77 GHz | room2 | 0.019 | 0.59-0.62 | 0.451 |
| 60 GHz | room1 | 0.087 | 0.76-0.78 | 0.489 |
| 60 GHz | room2 | 0.063 | 0.62-0.65 | 0.516 |

Identity does not transfer to another room: chance at 77 GHz, 3-4x chance at 60 GHz. With the time-gap result this
makes every identity number so far same-room, same-session. Likely reason: Doppler is velocity along the line to the
radar, so the same walk gives different Doppler patterns when the room makes people walk at different angles to
it; the frame-shuffle test shows the model uses this motion. Only 7 people, window level, one recipe.

**Cross-room, v4 CosFace vs v6 heading-normalised (8d, one seed).** Window accuracy in the held-out room: 77 GHz
room1 0.049 -> 0.065, room2 0.083 -> 0.101; 60 GHz room1 0.210 -> 0.232, room2 0.077 -> 0.094 (same-room val drops
0.03-0.08). v4 CosFace already transfers 1.5-4x better than v1 ArcFace. Per walk (`mp_xroom_tracks.py`, 77 GHz):
averaging does not help (track 0.06-0.12, whole recording 1-2 of 14 people): cross-room errors are systematic.

## 2026-12-18 (later): reproducible evaluation, leak-free splits, CPU decision tests

**Evaluation was not reproducible.** At test time each frame's points were reordered with the unseeded global
RNG before resampling to 64, so two evaluations of the same model differed by ~0.01 in set recall (up to 0.03
for one N). The order is now computed from each point's own values (`mp_data.prepare`, `train=False`): the same
window gets the same input in every script, batch and device. Every earlier difference under ~0.02 (e.g. fused v4
0.542 vs v7 0.555) is inside that noise.

**Splits are by group.** 107 group recordings per band are only 55 groups (most recorded twice). Pseudo-labels,
counting thresholds and `--scenes odd` now use `mp_core.group_half`, which keeps every recording of a group on one
side (the old even/odd split had 7 groups on both sides). Counting thresholds are cross-fitted on two group halves.

**Two rooms, not three.** 41 of 48 people walked alone in one room only (24 in room1, 31 in room2), so recognising
the room alone narrows 48 people to 24-31. Reports now print that room-level chance and a wrong-set control drawn
from the same room. Real scenes, 120 s, true N (v1 s0, 77 GHz): set recall 0.638, room-only chance 0.128,
same-room wrong set 0.072: identity is recognised well beyond the room, within a session.

**Session effect inside a room.** Gap between the same-room solo walk and the group recording: < 1 h 0.78,
1-6 h 0.65, 6-24 h 0.67; the 6 people seen both near and far 0.67 -> 0.58. Only 1 person in the group recordings
walked alone only in the other room, so the group recordings offer no usable cross-room test.

**Fusion count holds up.** With over/under rates: fused (60 GHz settings) N=3/4/5 exact 0.93/0.88/0.88, over-count
0.05/0.04/0.03; single radars mostly under-count crowds (N=5: 77 GHz exact 0.17, under 0.83). The gain is not ghost
tracks.

**CPU decision tests (`mp_cpu_tests.py`, v1 s0 77 GHz, solo validation windows, no training).**
- Points per frame dominates: accuracy 0.22 (8-14 points) -> 0.39 -> 0.53 -> 0.67 (30+). Densification (frame
  stacking, fusion at 128 points) is the main lever.
- Data per person: Spearman 0.24 (p 0.10); least-data third 0.47 vs most-data third 0.52. Balanced sampling: small.
- Route: enrolling on the fixed or the free route makes no difference (same route 0.544, other route 0.540); free
  route windows are harder either way (0.47 vs 0.62). The embedding does not encode the path.
- Walking angle to the radar: small effect (0.49 side-on -> 0.54 towards/away; within point bins 0.47 vs 0.49 at
  14-30 points). Radial speed: 0.44 slowest quartile -> 0.60 fastest (partly more points). Doppler-geometry
  augmentation is not supported by same-session data.
- Static points: no useful trend (extreme bins hold <100 windows). No static-point filter.

## Who from my list is in the room? (`mp_list_test.py`, v1 s0 77 GHz, CPU, no training)

Deployment-style test on the real group recordings: the system gets a list of 20 enrolled people and 120 s of a
recording, is not told how many people are present, and names the list members it thinks are in the room. Each
track may also be called "unknown" (threshold `tau`); `tau` and the evidence cut `rel` are tuned on one group half
and reported on the other. List fillers are drawn from the same room (honest; random fillers are mostly other-room
people the model rejects for free).

| same-room fillers, mean N=2-5 | exact set | recall | precision | count right |
|---|---|---|---|---|
| N told (reference) | 0.290 | 0.620 | 0.642 | 0.904 |
| N from track count | 0.170 | 0.509 | 0.685 | 0.375 |
| N from identity evidence | 0.177 | 0.620 | 0.701 | 0.345 |

- By crowd size (evidence rule): exact set 0.47 / 0.13 / 0.08 / 0.02 for N=2/3/4/5; recall 0.80 -> 0.47.
  Pairs are usable; 4-5 people are not, as an exact set.
- Random fillers flatter the result by about 0.03-0.06 exact and 0.05 precision.
- Fused tracking + 77 GHz naming (only the 77 GHz points of each fused track): counting improves (track-count
  rule 0.45 vs 0.38 right) but precision falls (0.59-0.60 vs 0.69-0.70), so no net gain. Fused tracks need a
  model trained on fused data (section 9 / 9b), not single-radar naming.
- A stranger in the room (one present person left off the list): precision falls 0.70 -> 0.63 (evidence rule,
  tuned tau 0.6-0.7); the unknown option only partly rejects people who are not enrolled.
- Counting is the main bottleneck for the exact set (0.18 -> 0.29 when N is told); naming of the people found
  stays near 0.6-0.7.

## 2026-12-23: notebook 9b (single seed screen; real group recordings, 120 s, mean N=2-5)

| model | solo val | true N | N estimated |
|---|---|---|---|
| 77 GHz v4 | 0.599 | 0.686 | 0.493 |
| 60 GHz v4 | 0.674 | 0.606 | 0.394 |
| fused v4, 64 points | 0.690 | 0.542 | 0.473 |
| 77 GHz v8 (v4 + walking speed) | 0.678 | 0.707 | 0.513 |
| 60 GHz v8 (v4 + walking speed) | 0.751 | 0.642 | 0.428 |
| fused v4, 128 points | 0.676 | 0.485 | 0.417 |

- Walking speed (v8) helps on both radars and every column: +0.02/+0.04 true N, +0.02/+0.03 N estimated,
  +0.08 solo val. Fused v4 reproduces its earlier 0.542 exactly (deterministic evaluation).
- 128 points per fused person-frame is worse than 64 (0.485 vs 0.542): the extra points land mainly in dense solo
  training frames, widening the density gap to the sparser group frames. Densifying training alone does not help.
- Solo validation does not rank models for groups: 60 GHz and fused have the best solo val but name people in
  groups worse than 77 GHz. Choose models on the real group recordings.

## 2026-12-23: notebook 9c, frame stacking (single seed screen; real group recordings, 120 s, mean N=2-5)

| model | solo val | true N | N estimated |
|---|---|---|---|
| 77 GHz v4 | 0.599 | 0.686 | 0.493 |
| 77 GHz v9 stacked | 0.678 | 0.718 | 0.512 |
| 60 GHz v4 | 0.674 | 0.606 | 0.394 |
| 60 GHz v9 stacked | 0.773 | 0.586 | 0.402 |

- Stacking lifts solo validation strongly on both radars (+0.08, +0.10) but group naming only on 77 GHz
  (+0.03 true N, +0.02 estimated); 60 GHz is flat (-0.02 / +0.01). Both changes are near single-seed noise.
- Decision: walking speed (variant 8) is not used as a feature. It changes from day to day, so its same-session
  gain would not carry to deployment; no stacking + speed variant.

**Does stacking pull in other people's points? No (`mp_stack_purity.py`, composite tracks, exact labels).** Share
of a frame's points from its own person: 77 GHz 0.965 -> 0.958 stacked, 60 GHz 0.954 -> 0.947; share of the track's
person unchanged (0.893, 0.864). Only 2-3% of stacked points come from a neighbour frame owned by someone else. The
flat 60 GHz result is not contamination; 60 GHz frames already carry more points (composite N=5: 18.5 vs 12.6), so
densifying them gains less. In crowds about 10-19% of a track's frames belong to another person (N=4-5: track
person 0.85 / 0.81 with frame purity 0.95 / 0.94): track switches, not mixed frames. Composites have no occlusion.

## 2026-12-23: what separates solo from group frames (CPU, `mp_gap_test.py`, v1 s0 77 GHz)

Group windows differ from solo training windows in density (77 GHz frames with < 14 points: 24% solo vs 36%
group) and in tracker gaps (windows with a missed frame: 7% solo vs 54% group; 60 GHz 60% vs 86%). Imposing real
group patterns on clean solo validation windows (exact labels): clean 0.516 -> gaps 0.498 -> group density 0.388
-> both 0.375. Filling gaps with the last frame recovers nothing (0.495). Composite crowd tracks: window accuracy
0.367 / 0.312 / 0.228 / 0.193 for N=2-5. Density explains about half the solo-to-crowd drop for this model; the
rest grows with N (track switches, nearby people). v1 has no sparsity augmentation: rerun on v4 before building
a density-matched augmentation.

**Group recall without unenrolled people.** 17 people walk only in groups (no solo walk); 40 of 107 recordings
contain one. Only enrolled people are scored. On the 67 recordings where everyone present is enrolled: 120 s, true
N 0.796 / 0.676 / 0.561 / 0.500 for N=2-5 (mean 0.633, all recordings 0.638). The headline is not inflated.
Groups: 55 (28 / 15 / 8 / 4 for N=2-5), 52 of them recorded twice (fixed and free route).

**Single person, fixed route vs free walking (notebook 9d-route, same models and held-out walking as 9d).**
Last 15% of each solo recording, 48 identities, 3 s / 10 s: 77 GHz v4 fixed 0.732 / 0.978, free 0.568 / 0.855;
60 GHz v4 fixed 0.819 / 0.992, free 0.632 / 0.918; fused v4 fixed 0.836 / 0.979, free 0.634 / 0.897. Free walking is
0.16-0.20 lower per window, 0.07-0.12 lower at 10 s. Fixed-route tails give only 15-17 thirty-second spans, too few
to quote.

## 2026-12-24: new-walk fixes (mp_newwalk.py, variant 11)

**Intensity reliance, same walk (77 GHz v1, CPU).** Setting the intensity channel to its frame mean at test time drops
same-walk window accuracy from 0.514 to 0.090 (10 s: 0.834 -> 0.087). The model leans heavily on received power,
which depends on clothing and the recording; multi-day training learns to ignore it (Pegoraro & Rossi 2021). The
test-time ablation is out of distribution, so the real test is variant 11 (variant 4 without intensity) trained
with --hold-route (notebook 9g). BatchNorm re-estimation on the same walk changes nothing (0.514 -> 0.514), as
it should.
