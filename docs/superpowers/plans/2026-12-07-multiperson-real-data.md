# Multi-person gait ID on real people-gait recordings (single radar)

Supersedes the composite-only evaluation in `2026-12-04-multiperson-pipeline.md`
(that plan's tracker/sim pieces are reused). Basis: `results/mp_audit_summary.json`
(audit of all 424 raw files) and the literature review of 2026-12-07.

## Goal

Identify who is walking in real 2-5-person scenes recorded by one radar, using a
model trained only on single-person recordings, and measure what each component
adds (ablation ladder), per number of people N and per radar band.

## Facts this plan is built on (from the audit)

- 107 multi-person recordings per band (N=2: 56, 3: 28, 4: 15, 5: 8). 65 of the
  2-4-person ones contain only people who also have single-person data; N=5 has
  only 2 such recordings (15 min) -> reported as anecdote only.
- 17 multi-person walkers never appear alone -> usable as open-set "unknowns".
- No per-point identity labels in real scenes; only the set of people per recording.
- 77 GHz caps at 64 points/frame: a person has ~21 pts alone, ~13 at N=5.
- Per-frame DBSCAN gets the people count right 15-73% of the time; at N=5 it
  under-counts (merges people) in 83% of frames.
- Frame counter resets once near the top of most files (0.3 s median leftover
  burst); timestamps are monotonic in file order. Radar keeps running with no
  points for up to 386 s at times -> split recordings at time gaps > 1 s.

- A centred single-person frame (pg_prep) has ~1.2 m x/y spread: it includes
  clutter/multipath, not only the body. In multi-person scenes the model only sees
  the tracker's cluster points -> **training data also goes through the tracker**
  (largest track of each single-person recording), so train and test inputs match.
- Intensity is heavy-tailed (median 167, max 7928) -> log1p, then per-band standardise.

## Protocol

- **Train**: all 48 single-person people, single-person recordings, one model
  per band. Last 15% (by time) of each person's recording per band = held-out
  validation (model selection + composite scenes). No multi-person data in training.
- **Test A (real)**: tracker -> tracks -> windows -> identities, on real multi-person
  recordings (different sessions from training -> no leakage).
  - *Set hit-rate*: per recording, confirmed tracks are assigned one-to-one to the
    48 enrolled identities **without knowing the true set**; hit-rate =
    |predicted ∩ true| / N. Chance ≈ N/48.
  - *Window hit-rate*: fraction of windows whose top-1 identity is in the true set.
  - *Counting*: confirmed-track count vs N per frame.
  - Split by N, band, fixed/free route. Recordings with unknown walkers are
    reported separately (open-set: are the extra tracks rejected?).
- **Test B (composite, exact labels)**: overlay real uncentred held-out tails of
  N people (their real paths -> natural crossings), subsample to the band's point
  cap (64 for 77 GHz) to mimic saturation. Gives per-window accuracy, swap rate,
  and the tracker's point-level purity. Best case (no occlusion).
- **Gate**: one-person composite = plain held-out validation accuracy.

## Ablation ladder (each step measured on A and B)

| # | Variant | Where |
|---|---|---|
| 0 | baseline: x,y,z,doppler; current GaitNet; simple tracker | GPU train |
| 1 | + intensity channel (5 ch, per-band standardised) | GPU train |
| 2 | + point flow (Doppler change to nearest point in next frame, HDNet) | GPU train |
| 3 | + sparsity augmentation (keep 40-100% of real points before resampling, jitter, stray points from another person) | GPU train |
| 4 | + identity smoothing per track (EMA) + one-to-one assignment (Pegoraro & Rossi) | eval only |
| 5 | + tracker: m/n confirmation, merge handling, split clusters holding 2 predicted tracks | local tracker |
| 6 | + identity-based swap repair after crossings | eval only |
| 7 | + skip bad frames (merged / < k points) in windows | local tracker + eval |

Seeds: 3 per variant per band (0,1,2), more for the final variant if close.

## Files

**Local (CPU, needs the raw CSVs)**
- `code/mp_raw.py` - one robust CSV reader: file order, (segment, frame) keys,
  glitch filter (same rule as `pg_prep.py`), split at gaps > 1 s, 5 channels.
- `code/mp_prep.py` - writes `prepared_pg_raw_single.npz` and
  `prepared_pg_raw_multi.npz`: variable-size uncentred frames
  (points, frame_off, frame_t, seg_off, per-segment metadata).
- `code/mp_viz.py` - step 0 figures (`figures/mp_*.png`, GIF):
  same person on both radars; grid of people (model view); real 1..5-person
  scenes with trails; animated 3-person scene.
- `code/mp_tracker.py` - tracker (variants 0 and 5), tuned locally.
- `code/mp_scenes.py` - runs the tracker on every multi-person recording and on
  composites -> `prepared_pg_tracks.npz` (per-track frames + flags) + tracker
  metrics (counting accuracy, composite purity/swap rate) in `results/mp_tracker_*.json`.
- `code/mp_audit.py` - done.

**GPU (Colab notebook `code/colab_multiperson.ipynb`)**
- `code/mp_data.py` - Dataset over the raw-frame npz: resample to 64 + centre per
  frame (same as training data), optional intensity / point flow / sparsity aug.
- `code/mp_train.py` - train GaitNet(+ArcFace) on 48 people, one band, one variant;
  saves checkpoint + validation accuracy/AUROC.
- `code/mp_eval.py` - embeds tracks (real + composite), applies variants 4/6/7,
  writes `results/runs_mp/eval_*.json`. Cheap; also runs locally.
- `code/mp_aggregate.py` - tables + plots per N / band / variant.
- `code/model.py` - `GaitNet(cin=...)` so 4/5/6 channels work (default 4, no
  change for existing scripts).
- `code/make_colab_zip.py` - add the new npz files (`--mp`).

## Order

1. Local: `mp_raw` + `mp_prep` (+ checks: frames/segments match the audit; centred
   64-point resample of a single-person track ≈ `pg_prep` output).
2. Local: `mp_viz` step 0 figures -> look at the data.
3. Local: tracker + `mp_scenes` (tune on single-person + composites, then real).
4. Local: `mp_data`/`mp_train` smoke test on CPU (1 epoch, few windows).
5. Colab: train variants 0-3 x 2 bands x 3 seeds; `mp_eval` for variants 0-7.
6. Aggregate, log in `RESEARCH_LOG.md`.

## Not doing

Two-radar fusion, occlusion simulation, new end-to-end multi-person network,
changing `pg_prep.py` (keeps the existing Colab results reproducible; its two small
flaws are fixed only in `mp_raw.py` and logged).
