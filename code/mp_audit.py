"""Audit the raw people-gait recordings (1-5 co-walking people) before any
multi-person modelling.

people-gait stores room{1,2}/<N>/{fixed_route,free_route}/{60Ghz,77Ghz}_radar/<ids>.csv,
where N is the number of people walking at once and <ids> lists who they were.
There are no per-point identity labels; only the set of people per recording is known.

Per-file checks (results/mp_audit_files.csv):
  - parse/NaN rows, glitch points (|xyz| >= 10 m or |doppler| >= 8 m/s, same rule
    as pg_prep.py), '# Obj' column vs actual rows per frame
  - frame-number gaps, timestamp frame rate, duration
  - points per frame (does it grow with N?), zero-Doppler (static) fraction
  - spatial extent (1st-99th percentile) after glitch removal
  - DBSCAN cluster count in the ground plane (x, y) on sampled frames vs N
Cross-file checks (printed + results/mp_audit_summary.json):
  - filename id count == N, duplicate ids, 77/60 GHz pairing and time overlap
  - which recordings contain only people from the single-person set (usable
    for identification) and, per seed, only people from the held-out
    fine-tune group of xr_split (usable without retraining)
"""
import json, re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

import paths

ROOT = Path(paths.PEOPLE_GAIT)
MAX_RANGE_M, MAX_SPEED_MS = 10.0, 8.0
EPS_M, MIN_SAMPLES, N_SAMPLE_FRAMES = 0.5, 3, 300
PAT = re.compile(r"(room\d)[/\\](\d)[/\\](\w+_route)[/\\](\w+_radar)[/\\]([\d_]+)\.csv$")


def audit_file(path):
    m = PAT.search(str(path))
    room, n, route, device, stem = m.group(1), int(m.group(2)), m.group(3), m.group(4), m.group(5)
    ids = [int(s) for s in stem.split("_")]
    rec = dict(file=str(path.relative_to(ROOT)), room=room, n=n, route=route,
               device=device, stem=stem, n_ids=len(ids), dup_ids=len(set(ids)) != len(ids))
    try:
        d = pd.read_csv(path)
    except Exception as e:  # noqa: BLE001 - audit records any failure
        rec["error"] = f"{type(e).__name__}: {e}"
        return rec
    d.columns = ["frame", "nobj", "x", "y", "z", "dop", "inten", "yy", "mo", "dd", "hh", "mi", "ss"]
    rec["rows"] = len(d)
    nan = d[["frame", "x", "y", "z", "dop"]].isna().any(axis=1)
    rec["nan_rows"] = int(nan.sum())
    d = d[~nan]

    # The frame counter restarts once near the top of most files (a 1-2 s burst of
    # leftover frames from the previous recording precedes frame 1), while the
    # timestamps stay monotonic in file order. So frames are keyed by
    # (segment, frame) in file order, never sorted by frame number alone.
    d["seg"] = np.concatenate([[0], np.cumsum(np.diff(d["frame"].to_numpy()) < 0)])
    d["t"] = d.dd * 86400 + d.hh * 3600 + d.mi * 60 + d.ss
    rec["frame_resets"] = int(d["seg"].max())
    pre = d[d["seg"] < d["seg"].max()]
    rec["pre_reset_rows"] = len(pre)
    rec["pre_reset_s"] = float(pre["t"].max() - pre["t"].min()) if len(pre) else 0.0
    rec["time_backwards"] = int((np.diff(d["t"].to_numpy()) < -0.05).sum())

    # '# Obj' should equal the number of rows sharing that frame
    grp = d.groupby(["seg", "frame"], sort=False)
    rec["nobj_mismatch_frac"] = float((grp.size() != grp["nobj"].first()).mean())

    glitch = ~((d[["x", "y", "z"]].abs() < MAX_RANGE_M).all(axis=1) & (d["dop"].abs() < MAX_SPEED_MS))
    rec["glitch_frac"] = float(glitch.mean())
    d = d[~glitch].copy()
    d["fkey"] = d["seg"] * 10**7 + d["frame"]

    per = d.groupby("fkey", sort=False).agg(seg=("seg", "first"), frame=("frame", "first"), t=("t", "first"))
    frames = per.index.to_numpy()
    rec["frames"] = len(frames)
    gaps = np.concatenate([np.diff(g.frame.to_numpy()) for _, g in per.groupby("seg")])
    rec["frame_gap_frac"] = float((gaps > 1).mean()) if len(gaps) else 0.0
    t = per["t"].to_numpy()
    dt = np.diff(t)
    rec["t_start"], rec["t_end"] = float(t[0]), float(t[-1])
    rec["dur_s"] = float(t[-1] - t[0])
    rec["median_dt"] = float(np.median(dt)) if len(dt) else np.nan
    rec["neg_dt"] = int((dt < -0.05).sum())
    rec["long_gap_s"] = float(dt.max()) if len(dt) else 0.0
    rec["gaps_gt_1s"] = int((dt > 1.0).sum())

    ppf = d.groupby("fkey").size()
    rec["pts_per_frame_med"] = float(ppf.median())
    rec["pts_per_frame_p90"] = float(ppf.quantile(0.9))
    rec["static_frac"] = float((d["dop"] == 0).mean())
    for c in "xyz":
        rec[f"{c}_p01"], rec[f"{c}_p99"] = (float(v) for v in d[c].quantile([0.01, 0.99]))

    # ground-plane cluster count on sampled frames (moving + static points)
    rng = np.random.default_rng(0)
    pick = rng.choice(frames, min(N_SAMPLE_FRAMES, len(frames)), replace=False)
    g = d[d["fkey"].isin(pick)].groupby("fkey")
    ks = []
    for _, fr in g:
        xy = fr[["x", "y"]].to_numpy()
        lab = DBSCAN(eps=EPS_M, min_samples=MIN_SAMPLES).fit_predict(xy) if len(xy) >= MIN_SAMPLES else []
        ks.append(len(set(lab) - {-1}))
    ks = np.array(ks)
    # variant: drop static (zero-Doppler) points and pool 3 consecutive frames,
    # the usual remedy for sparse per-frame clouds
    order = per.index.to_numpy()
    pos = {k: i for i, k in enumerate(order)}
    km = []
    for f in pick:
        i = pos[f]
        win = order[max(0, i - 1): i + 2]
        pts = d[d["fkey"].isin(win) & (d["dop"] != 0)][["x", "y"]].to_numpy()
        lab = DBSCAN(eps=EPS_M, min_samples=MIN_SAMPLES * 2).fit_predict(pts) if len(pts) >= MIN_SAMPLES * 2 else []
        km.append(len(set(lab) - {-1}))
    km = np.array(km)
    rec["mv3_clusters_med"] = float(np.median(km))
    rec["mv3_clusters_eq_n"] = float((km == n).mean())
    rec["mv3_clusters_lt_n"] = float((km < n).mean())
    rec["clusters_med"] = float(np.median(ks))
    rec["clusters_eq_n"] = float((ks == n).mean())
    rec["clusters_lt_n"] = float((ks < n).mean())
    rec["clusters_gt_n"] = float((ks > n).mean())
    return rec


def main():
    files = sorted(ROOT.glob("room*/*/*_route/*_radar/*.csv"))
    print(f"auditing {len(files)} files ...", flush=True)
    with Pool(4) as p:
        recs = p.map(audit_file, files, chunksize=4)
    df = pd.DataFrame(recs)
    out_csv = Path(paths.RESULTS) / "mp_audit_files.csv"
    df.to_csv(out_csv, index=False)
    S = {}

    errs = df[df.get("error").notna()] if "error" in df else df.iloc[:0]
    S["unreadable"] = errs["file"].tolist()
    df = df[df.get("error").isna()] if "error" in df else df
    S["id_count_mismatch"] = df.loc[df.n_ids != df.n, "file"].tolist()
    S["duplicate_ids"] = df.loc[df.dup_ids, "file"].tolist()

    # 77/60 GHz pairing: same room/n/route/stem on both radars
    key = ["room", "n", "route", "stem"]
    piv = df.pivot_table(index=key, columns="device", values="t_start", aggfunc="first")
    S["unpaired"] = [list(map(str, k)) for k, r in piv.iterrows() if r.isna().any()]
    a = df[df.device == "77Ghz_radar"].set_index(key)
    b = df[df.device == "60Ghz_radar"].set_index(key)
    j = a[["t_start", "t_end", "dur_s"]].join(b[["t_start", "t_end", "dur_s"]], rsuffix="_60", how="inner")
    ov = (np.minimum(j.t_end, j.t_end_60) - np.maximum(j.t_start, j.t_start_60)).clip(lower=0)
    j["overlap_frac"] = ov / np.maximum(j.dur_s, j.dur_s_60)
    S["pair_overlap_frac"] = dict(zip(["min", "median"], [float(j.overlap_frac.min()), float(j.overlap_frac.median())]))
    S["pairs_low_overlap"] = [list(map(str, k)) for k in j.index[j.overlap_frac < 0.8]]

    # identity coverage
    single = set(int(s) for s in df.loc[df.n == 1, "stem"])
    multi = df[(df.n > 1) & (df.device == "77Ghz_radar")].copy()
    multi["ids"] = multi.stem.map(lambda s: set(map(int, s.split("_"))))
    multi["all_known"] = multi.ids.map(lambda s: s <= single)
    multi["n_unknown"] = multi.ids.map(lambda s: len(s - single))
    S["multi_people_ids_total"] = len(set().union(*multi.ids))
    S["multi_people_ids_not_in_single"] = sorted(set().union(*multi.ids) - single)
    S["multi_recordings_by_n"] = {int(k): int(v) for k, v in multi.groupby("n").size().items()}
    S["multi_all_known_by_n"] = {int(k): int(v) for k, v in multi.groupby("n").all_known.sum().items()}
    S["multi_all_known_minutes_by_n"] = {
        int(k): round(float(v) / 60, 1) for k, v in multi[multi.all_known].groupby("n").dur_s.sum().items()}

    # held-out fine-tune group per seed (needs the prepared single-person npz)
    try:
        import data, xr_split
        D = data.load(paths.PG_PREPARED)
        per_seed = {}
        for seed in range(10):
            ft = set(xr_split.pick_finetune_subjects(D, seed))
            usable = multi[multi.ids.map(lambda s: s <= ft)]
            per_seed[seed] = {int(k): int(v) for k, v in usable.groupby("n").size().items()}
        S["multi_all_in_finetune_group_by_seed"] = per_seed
    except Exception as e:  # noqa: BLE001
        S["multi_all_in_finetune_group_by_seed"] = f"skipped: {type(e).__name__}: {e}"

    # per (n, device) aggregate
    agg = df.groupby(["n", "device"]).agg(
        files=("file", "size"), minutes=("dur_s", lambda s: round(s.sum() / 60, 1)),
        median_dt=("median_dt", "median"), pts_med=("pts_per_frame_med", "median"),
        pts_p90=("pts_per_frame_p90", "median"), static=("static_frac", "median"),
        glitch=("glitch_frac", "mean"), frame_gaps=("frame_gap_frac", "mean"),
        nobj_mismatch=("nobj_mismatch_frac", "mean"),
        x_span=("x_p99", "median"), y_span=("y_p99", "median"),
        clusters_med=("clusters_med", "median"), clusters_eq_n=("clusters_eq_n", "mean"),
        clusters_lt_n=("clusters_lt_n", "mean"), clusters_gt_n=("clusters_gt_n", "mean"),
        mv3_eq_n=("mv3_clusters_eq_n", "mean"), mv3_lt_n=("mv3_clusters_lt_n", "mean"),
        resets=("frame_resets", "mean"), pre_reset_s=("pre_reset_s", "median"),
        gaps_gt_1s=("gaps_gt_1s", "sum"), max_gap_s=("long_gap_s", "max"))
    S["by_n_device"] = json.loads(agg.reset_index().to_json(orient="records"))
    S["files_neg_dt"] = df.loc[df.neg_dt > 0, "file"].tolist()
    S["frame_resets_count"] = {int(k): int(v) for k, v in df.frame_resets.value_counts().items()}
    S["pre_reset_s"] = {"median": float(df.pre_reset_s.median()), "max": float(df.pre_reset_s.max())}
    S["files_time_backwards"] = df.loc[df.time_backwards > 0, "file"].tolist()
    S["files_long_gap_gt_1s"] = df.loc[df.long_gap_s > 1.0, ["file", "long_gap_s"]].values.tolist()
    S["n_gaps_gt_1s_total"] = int(df.gaps_gt_1s.sum())

    out_json = Path(paths.RESULTS) / "mp_audit_summary.json"
    out_json.write_text(json.dumps(S, indent=1, default=str))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(agg.round(3).to_string())
    for k, v in S.items():
        if k != "by_n_device":
            print(f"{k}: {v if not isinstance(v, list) or len(v) <= 12 else f'{len(v)} items, e.g. {v[:6]}'}")
    print(f"-> {out_csv}\n-> {out_json}")


if __name__ == "__main__":
    main()
