"""CPU checks that decide what to build next, using one trained model and no training.

T2  data per person vs accuracy   -> is balanced sampling worth a run?
T3  route transfer                 -> does the embedding depend on the walked path (fixed vs free route)?
T4  walking angle / radial speed   -> is a Doppler-geometry augmentation worth a run?
T5  static (zero-Doppler) points   -> is a static-point filter worth a run?

Solo windows of one band: training part (first 85% of each recording) for enrolment, validation part (last
15%) for testing. Everything is same-session, so absolute numbers are optimistic; the CONTRASTS are the point.

python mp_cpu_tests.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

import mp_data as M
import paths
from mp_core import load_model

STATIC_MPS = 0.05          # |Doppler| below this counts as a static point


def embed(net, ck, F, win):
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            zs.append(torch.nn.functional.normalize(net(M.prepare(x, c, ck["variant"], train=False)), dim=1).numpy())
    return np.concatenate(zs)


def geometry(F, win):
    """per window: |cos| between walking direction and line of sight, mean |radial speed| of the person
    (frame-mean Doppler), share of static points, mean points per frame."""
    out = []
    for i in range(0, len(win), 512):
        x, c = F.gather(win[i:i + 512, 1])
        valid = torch.arange(x.shape[2])[None, None] < c[..., None]
        w = valid.float()
        n = w.sum(2).clamp(min=1)
        cen = (x[..., :2] * w[..., None]).sum(2) / n[..., None]                     # (B,T,2)
        tt = torch.arange(x.shape[1], dtype=torch.float32) - (x.shape[1] - 1) / 2
        vel = ((cen - cen.mean(1, keepdim=True)) * tt[None, :, None]).sum(1)       # LS direction (B,2)
        h = vel / vel.norm(dim=1, keepdim=True).clamp(min=1e-6)
        los = cen.mean(1) / cen.mean(1).norm(dim=1, keepdim=True).clamp(min=1e-3)
        cos = (h * los).sum(1).abs()
        dop = ((x[..., 3] * w).sum(2) / n).abs().mean(1)
        static = ((x[..., 3].abs() < STATIC_MPS) & valid).float().sum((1, 2)) / w.sum((1, 2)).clamp(min=1)
        out.append(np.stack([cos.numpy(), dop.numpy(), static.numpy(), c.float().mean(1).numpy()], 1))
    return pd.DataFrame(np.concatenate(out), columns=["cos", "radial_speed", "static_share", "points"])


def binned(df, col, bins, labels=None):
    g = df.groupby(pd.cut(df[col], bins, labels=labels, include_lowest=True), observed=True)
    return g.agg(acc=("ok", "mean"), windows=("ok", "size")).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_cpu_tests.json"))
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    net, W, classes, ck = load_model(a.model)
    band = ck["band"]
    T = M.load(a.tracks)
    F = M.Frames(T, torch.device("cpu"))
    solo = (T["trk_band"] == band) & (T["trk_kind"] == 0)
    tr_tr, va_tr = np.where(solo & (T["trk_split"] == 0))[0], np.where(solo & (T["trk_split"] == 1))[0]
    w_tr, w_va = M.build_windows(T, tr_tr), M.build_windows(T, va_tr)
    y_tr, y_va = T["trk_label"][w_tr[:, 0]], T["trk_label"][w_va[:, 0]]
    route = lambda w: T["scene_route"][T["trk_scene"][w[:, 0]]]
    r_tr, r_va = route(w_tr), route(w_va)
    print(f"{band}: {len(w_tr)} train / {len(w_va)} val solo windows; embedding ...", flush=True)
    z_tr, z_va = embed(net, ck, F, w_tr), embed(net, ck, F, w_va)
    cl = np.array(classes)
    pred = cl[(z_va @ W.T).argmax(1)]
    res = {"model": os.path.basename(a.model), "band": band}

    # ---- T2: training data per person vs that person's validation accuracy ----------
    mins = pd.Series(y_tr).value_counts() * M.STEP * 0.1 / 60       # minutes of training windows (hop 1 s)
    pp = pd.DataFrame(dict(person=y_va, ok=pred == y_va)).groupby("person").ok.mean()
    d2 = pd.DataFrame(dict(minutes=mins.reindex(pp.index), acc=pp)).dropna()
    rho, p = spearmanr(d2.minutes, d2.acc)
    d2["third"] = pd.qcut(d2.minutes, 3, labels=["least data", "middle", "most data"])
    t2 = d2.groupby("third", observed=True).agg(minutes=("minutes", "median"), acc=("acc", "mean"), people=("acc", "size"))
    print("\nT2  training minutes per person vs validation accuracy (per person)")
    print(f"    Spearman rho {rho:.2f} (p {p:.3f}); range {d2.minutes.min():.1f}-{d2.minutes.max():.1f} min")
    print("    " + t2.round(3).to_string().replace("\n", "\n    "))
    res["T2"] = dict(spearman=float(rho), p=float(p), by_third={str(k): dict(v) for k, v in t2.round(4).iterrows()})

    # ---- T3: route transfer with nearest-prototype enrolment ------------------------
    both = sorted(set(y_tr[r_tr == "fixed_route"]) & set(y_tr[r_tr == "free_route"])
                  & set(y_va[r_va == "fixed_route"]) & set(y_va[r_va == "free_route"]))
    t3 = {}
    for enrol in ("fixed_route", "free_route"):
        proto = np.stack([z_tr[(y_tr == p) & (r_tr == enrol)].mean(0) for p in both])
        proto /= np.linalg.norm(proto, axis=1, keepdims=True)
        for test in ("fixed_route", "free_route"):
            m = (r_va == test) & np.isin(y_va, both)
            hit = np.array(both)[(z_va[m] @ proto.T).argmax(1)] == y_va[m]
            t3[f"enrol {enrol[:-6]} -> test {test[:-6]}"] = (float(hit.mean()), int(m.sum()))
    print(f"\nT3  route transfer: nearest prototype among {len(both)} people who walked both routes "
          f"(chance {1 / max(len(both), 1):.3f})")
    for k, (v, n) in t3.items():
        print(f"    {k:34s} {v:.3f}  ({n} windows)")
    same = np.mean([t3["enrol fixed -> test fixed"][0], t3["enrol free -> test free"][0]])
    cross = np.mean([t3["enrol fixed -> test free"][0], t3["enrol free -> test fixed"][0]])
    print(f"    same route {same:.3f}  vs other route {cross:.3f}  (drop {same - cross:+.3f})")
    res["T3"] = dict(people=len(both), table=t3, same_route=float(same), other_route=float(cross))

    # ---- T4 / T5: geometry, speed, static points ------------------------------------
    g = geometry(F, w_va)
    g["ok"] = pred == y_va
    g["route"] = r_va
    t4a = binned(g, "cos", [0, 0.3, 0.6, 0.85, 1.0])
    t4b = binned(g, "radial_speed", list(np.quantile(g.radial_speed, [0, .25, .5, .75, 1])))
    t5 = binned(g, "static_share", [0, 0.02, 0.1, 0.25, 1.0])
    t4p = binned(g, "points", [0, 8, 14, 20, 30, 65])
    print("\nT4a accuracy by |cos(walking direction, line of sight)|: 1 = walking straight to/from the radar")
    print("    " + t4a.to_string().replace("\n", "\n    "))
    print("\nT4b accuracy by mean |radial speed| (m/s, quartiles)")
    print("    " + t4b.to_string().replace("\n", "\n    "))
    print(f"\nT5  accuracy by share of static points (|Doppler| < {STATIC_MPS} m/s); median share "
          f"{g.static_share.median():.3f}")
    print("    " + t5.to_string().replace("\n", "\n    "))
    print("\n    (reference) accuracy by points per frame")
    print("    " + t4p.to_string().replace("\n", "\n    "))
    # does |cos| matter beyond point count? accuracy by cos within point bins
    g["pbin"] = pd.cut(g.points, [0, 14, 30, 65])
    g["cbin"] = pd.cut(g.cos, [0, 0.6, 1.0], labels=["side-on", "towards/away"], include_lowest=True)
    t4c = g.pivot_table(index="pbin", columns="cbin", values="ok", aggfunc="mean", observed=True).round(3)
    print("\n    |cos| effect within point-count bins (rows: points per frame)")
    print("    " + t4c.to_string().replace("\n", "\n    "))
    for k, t in (("T4_cos", t4a), ("T4_speed", t4b), ("T5_static", t5), ("points", t4p)):
        res[k] = {str(i): dict(v) for i, v in t.iterrows()}
    res["T4_cos_within_points"] = {str(i): {str(c): v for c, v in r.items()} for i, r in t4c.iterrows()}
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("->", a.out)


if __name__ == "__main__":
    main()
