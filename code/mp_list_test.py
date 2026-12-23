"""Who from my list is in the room? A deployment-style test on the real group recordings (CPU, no training).

The system gets a LIST of ~20 enrolled people and a recording, is NOT told how many people are present, and must
output the set of list members in the room. Scored per 120 s span: exact set right, recall, precision, and whether
the number named equals the number of list members present.

A  list fillers from the SAME ROOM vs RANDOM (41 of 48 people walked alone in one room only, so random fillers are
   mostly other-room people that the model rejects for free; same-room fillers are the honest case)
B  FUSED tracking + single-radar naming: tracks from the fused two-radar tracker (far better crowd counting), each
   named by the 77 GHz model fed only the 77 GHz points inside the track; compared with the 77 GHz tracker alone
D  a STRANGER: one person in the room is removed from the list; the right answer is the remaining list members, and
   naming the stranger as someone on the list costs precision

How many people (count rules):
  true N      told the number (reference only)
  tracks      median number of tracks alive per second in each 30 s chunk (fused tracker in B)
  evidence    every list member whose votes reach `rel` x the top vote
and an "unknown" option: a track is given a name only if its within-list probability reaches `tau`, otherwise it is
an unknown person (handles strangers and ghost tracks). `tau` and `rel` are tuned on one half of the groups and
reported on the other half (mp_core.group_half), both ways, pooled.

python mp_list_test.py --model ../results/runs_mp/model_77Ghz_radar_v1_s0.pt
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

import mp_data as M
import paths
from mp_core import MIN_CHUNK_WINDOWS, SCALE, chunk_ids, chunk_units, group_half, load_model, window_logp

LIST_SIZE, DRAWS, SPAN_CHUNKS, MAX_UNITS = 20, 5, 4, 6
TAUS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)
RELS = (0.2, 0.3, 0.4, 0.5, 0.6)


def scene_structs(T, win, cidx):
    """per real scene: chunks of units (window index arrays, longest first) and the tracks-alive count per chunk"""
    scene, chunk = chunk_ids(T, win)
    wt = T["t"][win[:, 1]]
    out = {}
    for s in np.unique(scene):
        if int(T["scene_kind"][s]) != 2 or int(T["scene_n"][s]) < 2:
            continue
        ws = np.where(scene == s)[0]
        true = [cidx[int(v)] for v in T["scene_ids"][s].split("_") if int(v) in cidx]
        chunks = []
        for c in np.unique(chunk[ws]):
            wc = ws[chunk[ws] == c]
            if len(wc) < MIN_CHUNK_WINDOWS:
                continue
            units = chunk_units(win, wc, MAX_UNITS, MIN_CHUNK_WINDOWS)
            if units:
                alive = pd.Series(win[wc, 0]).groupby(np.round(wt[wc]).astype(int)).nunique()
                chunks.append(dict(units=units, n_hat=int(np.clip(round(alive.median()), 1, MAX_UNITS))))
        if chunks and true:
            key = (str(T["scene_room"][s]), str(T["scene_route"][s]), "_".join(sorted(T["scene_ids"][s].split("_"))))
            out[int(s)] = dict(chunks=chunks, true=true, n=int(T["scene_n"][s]), room=key[0], key=key)
    return out


def decide(chunks, lp, L, rule, n_true, tau, rel):
    """set of list columns judged present in one span"""
    L = np.asarray(L)
    votes = np.zeros(len(L))
    ks = []
    for c in chunks:
        k = n_true if rule == "true N" else c["n_hat"] if rule == "tracks" else MAX_UNITS
        k = max(int(k), 1)
        ks.append(k)
        units = c["units"][:k]
        C = np.stack([lp[u][:, L].mean(0) for u in units])
        P = np.exp(C - C.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)     # probability within the list
        S = np.concatenate([P, np.full((len(units), len(units)), tau)], 1)       # + one "unknown" slot per track
        ri, ci = linear_sum_assignment(-S)
        for i, j in zip(ri, ci):
            if j < len(L):
                votes[j] += len(units[i])
    if votes.max() <= 0:
        return set()
    if rule == "evidence":
        return {int(L[j]) for j in np.where(votes >= rel * votes.max())[0]}
    k = n_true if rule == "true N" else int(round(np.median(ks)))
    return {int(L[j]) for j in np.argsort(-votes)[:k] if votes[j] > 0}


def make_lists(sc, room_people, everyone, stranger, rng):
    """(list, target) pairs for one scene: fillers from the same room or at random"""
    out = []
    for fill in ("same room", "random"):
        for _ in range(DRAWS):
            present = list(sc["true"])
            if stranger:
                present.remove(present[rng.integers(len(present))])      # in the room but not on the list
            pool = sorted((room_people[sc["room"]] if fill == "same room" else set(everyone)) - set(sc["true"]))
            fillers = rng.choice(pool, min(LIST_SIZE - len(present), len(pool)), replace=False).tolist()
            out.append((fill, present + fillers, set(present)))
    return out


def evaluate(structs, lp, half, room_people, everyone, tag):
    rows = []
    for s, sc in structs.items():
        rng = np.random.default_rng(s)
        for stranger in ((False, True) if len(sc["true"]) >= 2 else (False,)):
            lists = make_lists(sc, room_people, everyone, stranger, rng)
            for a0 in range(0, len(sc["chunks"]), SPAN_CHUNKS):
                ch = sc["chunks"][a0:a0 + SPAN_CHUNKS]
                for fill, L, target in lists:
                    for rule in ("true N", "tracks", "evidence"):
                        for tau in TAUS:
                            for rel in (RELS if rule == "evidence" else (None,)):
                                pred = decide(ch, lp, L, rule, len(target) if rule == "true N" else None, tau, rel)
                                hit = len(pred & target)
                                rows.append(dict(sys=tag, scene=s, half=int(half[s]), n=sc["n"], stranger=stranger,
                                                 fill=fill, rule=rule, tau=tau, rel=rel,
                                                 exact=float(pred == target), recall=hit / len(target),
                                                 precision=hit / len(pred) if pred else 0.0,
                                                 count_ok=float(len(pred) == len(target))))
    return pd.DataFrame(rows)


def cross_fit(df):
    """choose (tau, rel) per rule on one group half by mean exact-set rate, report the other half; pooled"""
    out = []
    keys = ["sys", "stranger", "fill", "rule"]
    for k, g in df.groupby(keys, dropna=False):
        for h in (0, 1):
            tune, test = g[g.half == h], g[g.half == 1 - h]
            if tune.empty or test.empty:
                continue
            sc = tune.groupby(["tau", "rel"], dropna=False).exact.mean()
            tau, rel = sc.idxmax()
            t = test[(test.tau == tau) & ((test.rel == rel) | (test.rel.isna() & pd.isna(rel)))]
            out.append(t.assign(chosen=f"tau {tau:g}" + ("" if pd.isna(rel) else f", rel {rel:g}")))
    d = pd.concat(out)
    per = d.groupby(keys + ["n", "scene"], dropna=False)[["exact", "recall", "precision", "count_ok"]].mean()
    tab = per.groupby(keys + ["n"], dropna=False).mean().reset_index()
    return tab, d.groupby(keys, dropna=False).chosen.agg(lambda x: sorted(set(x)))


def fused_77_logp(model, path, dev):
    """77 GHz model on the 77 GHz points inside fused tracks (channel 5 = source radar, 0 = 77 GHz)"""
    net, W, classes, ck = load_model(model, dev)
    T = M.load(path)
    F = M.Frames(T, dev)
    win = M.build_windows(T, np.where((T["trk_kind"] == 2))[0])
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            valid = torch.arange(x.shape[2])[None, None] < c[..., None]
            keep = valid & (x[..., 5] < 0.5)
            order = torch.argsort((~keep).float(), dim=-1, stable=True)          # 77 GHz points first
            x = x.gather(2, order[..., None].expand_as(x))[..., :5]
            zs.append(net(M.prepare(x.contiguous(), keep.sum(-1), ck["variant"], train=False)).numpy())
    cos = np.concatenate(zs) @ W.T
    lp = (SCALE * cos - np.log(np.exp(SCALE * cos).sum(1, keepdims=True))).astype(np.float32)
    return T, win, lp, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--fused", default=str(paths.PROJECT / "prepared_pg_tracks_fused.npz"))
    ap.add_argument("--out", default=str(paths.RESULTS / "mp_list_test.json"))
    a = ap.parse_args()
    dev = torch.device("cpu")
    torch.set_grad_enabled(False)
    band = torch.load(a.model, map_location="cpu")["band"]

    T = M.load(a.tracks)
    F = M.Frames(T, dev)
    win = M.build_windows(T, np.where((T["trk_band"] == band) & (T["trk_kind"] > 0))[0])
    lp, classes, _ = window_logp(a.model, T, F, win, dev)
    del F
    cidx = {c: i for i, c in enumerate(classes)}
    everyone = list(range(len(classes)))
    solo = np.where((T["trk_band"] == band) & (T["trk_kind"] == 0))[0]
    rm = np.array([str(x) for x in T["scene_room"]])[T["trk_scene"][solo]]
    room_people = {r: {cidx[int(l)] for l in T["trk_label"][solo[rm == r]] if int(l) in cidx} for r in set(rm)}
    single = scene_structs(T, win, cidx)
    half_single = group_half(T)
    print(f"{band} tracker: {len(single)} real recordings; room sizes "
          f"{ {r: len(p) for r, p in room_people.items()} }", flush=True)
    del T

    Tf, winf, lpf, _ = fused_77_logp(a.model, a.fused, dev)
    fused = scene_structs(Tf, winf, cidx)
    half_fused = group_half(Tf)
    common = {sc["key"] for sc in single.values()} & {sc["key"] for sc in fused.values()}
    single = {s: v for s, v in single.items() if v["key"] in common}
    fused = {s: v for s, v in fused.items() if v["key"] in common}
    print(f"fused tracker: {len(fused)} recordings matched to the {band} ones", flush=True)

    df = pd.concat([evaluate(single, lp, half_single, room_people, everyone, f"{band[:2]} GHz tracker"),
                    evaluate(fused, lpf, half_fused, room_people, everyone, "fused tracker, 77 GHz naming")])
    tab, chosen = cross_fit(df)
    res = {"model": os.path.basename(a.model), "list_size": LIST_SIZE, "span_s": SPAN_CHUNKS * 30}
    pd.set_option("display.width", 200)
    for (sysn, stranger, fill), g in tab.groupby(["sys", "stranger", "fill"]):
        print(f"\n=== {sysn} | list of {LIST_SIZE}, fillers: {fill} | "
              f"{'one person in the room is NOT on the list' if stranger else 'everyone present is on the list'}")
        for rule, gr in g.groupby("rule"):
            t = gr.set_index("n")[["exact", "recall", "precision", "count_ok"]]
            t.loc["mean 2-5"] = t.mean()
            print(f"  count rule: {rule:9s} (chosen on the other half: {chosen.loc[(sysn, stranger, fill, rule)]})")
            print("    " + t.round(3).to_string().replace("\n", "\n    "))
            res[f"{sysn}|{'stranger' if stranger else 'all listed'}|{fill}|{rule}"] = t.round(4).to_dict(orient="index")
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print("->", a.out)


if __name__ == "__main__":
    main()
