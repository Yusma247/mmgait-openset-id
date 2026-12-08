"""Two cheap checks on a trained identity model, no retraining needed.

A. Averaging over a track (does looking longer help?)
   Validation windows of each person's held-out solo recording are grouped into runs of K consecutive
   windows (K=1 is one 3 s window; K=10 is about 12 s of walking) and the embeddings are averaged.
   Closed-set accuracy against the K.

B. Enrol by mean embedding, with an "unknown" threshold (what a real site needs)
   A person is enrolled by the mean embedding of their training windows. A query (a run of K windows)
   is accepted as the nearest enrolled person only if its cosine similarity is >= tau, otherwise
   "unknown". tau is set from ENROLLED validation data only (the 5th percentile of the genuine scores), as in
   the earlier open-set work: no strangers are used to choose it.
   Strangers are people left out of the gallery:
     * --exclude-people K : the model was trained without those people too (mp_train.py --exclude-people);
                            this is the honest test
     * otherwise            K random people are left out of the gallery only. Their windows were still
                            seen in training, so the embedding already separates them: OPTIMISTIC.
   Reports: identification rate of enrolled people, false-alarm rate (strangers accepted), AUROC of
   known-vs-stranger, per K.

Writes results/runs_mp/open_<band>_v<variant>_s<seed>[_arch].json
"""
import argparse, json, os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import mp_data as M
import paths
from model import build_net

KS = (1, 3, 5, 10, 20)


def embed(net, F, T, win, variant, dev):
    zs = []
    with torch.no_grad():
        for i in range(0, len(win), 512):
            x, c = F.gather(win[i:i + 512, 1])
            zs.append(net(M.prepare(x, c, variant, train=False)).cpu().numpy())
    return np.concatenate(zs)


def runs_of(win, labels, k):
    """Index groups of k consecutive windows of one track (non-overlapping runs)."""
    out = []
    for tr in np.unique(win[:, 0]):
        idx = np.where(win[:, 0] == tr)[0]
        idx = idx[np.argsort(win[idx, 1])]
        for a in range(0, len(idx) - k + 1, k):
            out.append(idx[a:a + k])
    return out


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tracks", default=str(paths.PROJECT / "prepared_pg_tracks_full.npz"))
    ap.add_argument("--exclude-people", type=int, default=0,
                    help="how many people are strangers; must match the model's training (see header)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(paths.RUNS_MP))
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.model, map_location="cpu")
    arch = ck.get("arch", "pointnet-tcn")
    net = build_net(arch, emb_dim=ck["emb"], cin=ck["cin"]); net.load_state_dict(ck["net"]); net.to(dev).eval()
    T = M.load(a.tracks)
    F = M.Frames(T, dev)
    band = ck["band"]
    isb = T["trk_band"] == band
    tr_tr = np.where(isb & (T["trk_kind"] == 0) & (T["trk_split"] == 0))[0]
    va_tr = np.where(isb & (T["trk_kind"] == 0) & (T["trk_split"] == 1))[0]
    w_tr, w_va = M.build_windows(T, tr_tr), M.build_windows(T, va_tr)
    y_tr, y_va = T["trk_label"][w_tr[:, 0]], T["trk_label"][w_va[:, 0]]
    z_tr, z_va = embed(net, F, T, w_tr, ck["variant"], dev), embed(net, F, T, w_va, ck["variant"], dev)

    trained = set(ck["classes"])                       # people the model saw in training
    everyone = sorted(set(y_va.tolist()))
    rng = np.random.default_rng(a.seed)
    if a.exclude_people:
        strangers = sorted(set(everyone) - trained)    # honest: never seen in training
        honest = True
        if not strangers:
            raise SystemExit("--exclude-people given but the model was trained on everyone")
    else:
        strangers = sorted(rng.choice(everyone, 8, replace=False).tolist())
        honest = False
    enrolled = [p for p in everyone if p not in strangers and p in trained]
    proto = unit(np.stack([z_tr[y_tr == p].mean(0) for p in enrolled]))
    enr_idx = {p: i for i, p in enumerate(enrolled)}

    res = dict(model=os.path.basename(a.model), band=band, variant=ck["variant"], seed=ck["seed"], arch=arch,
               honest_strangers=honest, n_enrolled=len(enrolled), n_strangers=len(strangers), by_k={})
    for k in KS:
        groups = runs_of(w_va, y_va, k)
        if not groups:
            continue
        zq = unit(np.stack([z_va[g].mean(0) for g in groups]))
        yq = np.array([y_va[g[0]] for g in groups])
        sim = zq @ proto.T
        best, pred = sim.max(1), np.array(enrolled)[sim.argmax(1)]
        known = np.isin(yq, enrolled)
        # tau from enrolled people only: 5th percentile of genuine (correct-person) similarity
        gen = np.array([sim[i, enr_idx[yq[i]]] for i in np.where(known)[0]])
        tau = float(np.percentile(gen, 5))
        r = dict(n_known=int(known.sum()), n_stranger=int((~known).sum()), tau=tau,
                 closed_acc=float((pred[known] == yq[known]).mean()),
                 id_rate=float(((best[known] >= tau) & (pred[known] == yq[known])).mean()))
        if (~known).any():
            r["false_alarm"] = float((best[~known] >= tau).mean())
            r["auroc_known_vs_stranger"] = float(roc_auc_score(known, best))
        res["by_k"][k] = r
    out = os.path.join(a.out, f"open_{band}_v{ck['variant']}_s{ck['seed']}" + ("" if arch == "pointnet-tcn" else f"_{arch}")
                       + ("" if honest else "_optimistic") + ".json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"{band} v{ck['variant']} s{ck['seed']}: {len(enrolled)} enrolled, {len(strangers)} strangers "
          f"({'never seen in training' if honest else 'OPTIMISTIC: seen in training'})")
    print(f"{'K windows':>9} {'~secs':>6} {'closed acc':>10} {'id rate':>8} {'false alarm':>11} {'AUROC':>6}")
    for k, r in res["by_k"].items():
        print(f"{k:>9} {k + 2:>6} {r['closed_acc']:>10.3f} {r['id_rate']:>8.3f} "
              f"{r.get('false_alarm', float('nan')):>11.3f} {r.get('auroc_known_vs_stranger', float('nan')):>6.3f}")
    print("->", out)


if __name__ == "__main__":
    main()
