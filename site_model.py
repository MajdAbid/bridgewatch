"""Site-level construction classifier: did this bridge see construction 2016-2026 (label 1) or not (0)?
Inputs bridges/site_feats.npz (site_features.py) and labels from labels/bridge_labels.csv (uncertain sites dropped).
Models, all scored out-of-fold with whole 2x2 degree map blocks held out (5 folds x 5 repeats):
  tracker   no training: lasting-change area in the 400 m box (track.py)
  logreg    logistic regression on the 6 tracker summary features
  ae        temporal head on year-to-year AlphaEarth differences
  s2        temporal head on year-to-year differences of Siamese-encoder features of annual Sentinel-2 medians
  all       one head on s2 + ae differences + tracker features
Length and location are never inputs. Because US positives were picked as the longest bridges, results are also
reported on a matched subset: each negative paired with the nearest positive in (log length, lat, lon), same region.
Writes labels/site_eval.json, labels/site_eval.png and labels/site_scores.csv (every site, with a likely / watch / quiet band). Usage: <venv>/bin/python site_model.py"""
import json
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fetch_naip import ROOT

HOME = {"NY", "NJ", "CT", "PA"}
C40 = slice(44, 84)
FOLDS, REPEATS, EPOCHS = 5, 5, 300
torch.set_num_threads(4)


def auc(s, y):
    r = s.argsort().argsort() + 1.0
    for v in np.unique(s):  # tie-averaged ranks
        r[s == v] = r[s == v].mean()
    p = y == 1
    return float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))


class Head(nn.Module):
    """year-to-year differences (B, T-1, D) -> per-step MLP -> max+mean over time -> logit; + optional static features"""
    def __init__(s, dims, d_static):
        super().__init__()
        s.branch = nn.ModuleList(nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Dropout(0.3)) for d in dims)
        s.out = nn.Sequential(nn.Linear(64 * len(dims) + d_static, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(s, seqs, static):
        h = [torch.cat([b(x).amax(1), b(x).mean(1)], 1) for b, x in zip(s.branch, seqs)]
        return s.out(torch.cat(h + [static], 1))[:, 0]


def fit_predict(kind, F, y, tr, te, seed):
    if kind == "tracker":
        return F["trk"][te, 0]
    torch.manual_seed(seed)
    base, extra = kind.split("+")[0], kind.split("+")[1:]  # e.g. "all+naip+s1": extra inputs on top of a base model
    seqs = {"ae": ["ae"], "s2": ["s2"], "all": ["s2", "ae"], "logreg": []}[base] + (["s1"] if "s1" in extra else [])
    xs = [np.diff(F[k], axis=1) for k in seqs]
    st = np.concatenate([F["trk"] if base in ("logreg", "all") else np.zeros((len(y), 0), "float32")]
                        + ([F["naip"]] if "naip" in extra else []) + ([F["naipemb"]] if "naipemb" in extra else []), 1)
    norm = lambda a: (a - a[tr].mean(tuple(range(a.ndim - 1)))) / (a[tr].std(tuple(range(a.ndim - 1))) + 1e-6)
    xs, st = [torch.tensor(norm(a), dtype=torch.float32) for a in xs], torch.tensor(norm(st), dtype=torch.float32)
    m = nn.Linear(st.shape[1], 1) if kind == "logreg" else Head([a.shape[2] for a in xs], st.shape[1])
    run = (lambda i: m(st[i])[:, 0]) if kind == "logreg" else (lambda i: m([a[i] for a in xs], st[i]))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    yt = torch.tensor(y[tr], dtype=torch.float32)
    w = torch.tensor((1 - y[tr].mean()) / y[tr].mean())  # balance classes
    for _ in range(EPOCHS):
        m.train(); opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(run(tr), yt, pos_weight=w).backward(); opt.step()
    m.eval()
    with torch.no_grad():
        return run(te).numpy()


def folds(F, rng):
    blk = np.array([f"{int(float(a) // 2)}_{int(float(b) // 2)}" for a, b in zip(F["lat"], F["lon"])])
    u = rng.permutation(np.unique(blk))
    return [np.isin(blk, u[k::FOLDS]) for k in range(FOLDS)]


def matched(F, y):
    """each negative -> nearest unused positive in standardized (log length, lat, lon), same region (home / US)"""
    z = np.c_[np.log(F["length_m"].astype(float)), F["lat"].astype(float), F["lon"].astype(float)]
    z = (z - z.mean(0)) / z.std(0)
    home = np.isin(F["state"], list(HOME))
    keep, used = [], set()
    for i in np.where(y == 0)[0]:
        c = [j for j in np.where((y == 1) & (home == home[i]))[0] if j not in used]
        if c:
            j = min(c, key=lambda j: ((z[j] - z[i]) ** 2).sum())
            used.add(j); keep += [i, j]
    return np.array(sorted(keep))


def extras(D):
    """add per-site inputs from other sources, aligned to D's rows (zeros + a missing flag where a site has none):
    naip (11,)    naip_features.py: 10 DINOv2 patch-change stats (0.6 m aerial photos) + years between the photos
    naipemb (16,) PCA (no labels) of the after-minus-before DINOv2 embedding of the 400 m box
    s1   (11, 6)  s1_annual.py: per year, 400 m box mean VV, VH, VV temporal sd; square mean VV, VH; box minus square VV"""
    n = len(D["site"])
    f = ROOT / "naip_feats.npz"
    if f.exists():
        N = np.load(f); idx = {s: i for i, s in enumerate(N["site"])}
        D["naip"] = np.array([np.r_[N["stats"][idx[s]], N["gap"][idx[s]]] if s in idx else np.zeros(11) for s in D["site"]], "float32")
        dif = N["emb"][:, 1] - N["emb"][:, 0]; dif = dif - dif.mean(0)
        pc = dif @ np.linalg.svd(dif, full_matrices=False)[2][:16].T  # unsupervised PCA of the after-minus-before CLS embedding
        D["naipemb"] = np.array([pc[idx[s]] if s in idx else np.zeros(16) for s in D["site"]], "float32")
    cache = ROOT / "s1_feats.npz"  # per-site summaries of s1_annual.npz, so the models run without the 1.7 GB of radar stacks
    if cache.exists():
        C = np.load(cache); idx = {s: i for i, s in enumerate(C["site"])}
        D["s1"] = np.array([C["s1"][idx[s]] if s in idx else np.zeros((11, 6)) for s in D["site"]], "float32")
        return D
    S1 = np.zeros((n, 11, 6), "float32")
    for i, s in enumerate(D["site"]):
        g = ROOT / s / "track" / "s1_annual.npz"
        if g.exists():
            x = np.load(g)["x"].astype("float32"); x[x == 0] = np.nan
            with np.errstate(all="ignore"):
                b, q = np.nanmean(x[:, :, C40, C40], (2, 3)), np.nanmean(x[:, :2], (2, 3))
            v = np.c_[b, q, b[:, 0] - q[:, 0]]
            for t in range(11):  # missing years: nearest year with data
                if not np.isfinite(v[t]).all():
                    good = [j for j in range(11) if np.isfinite(v[j]).all()]
                    v[t] = v[min(good, key=lambda j: abs(j - t))] if good else 0
            S1[i] = v
    D["s1"] = S1
    if S1.any():
        np.savez_compressed(cache, site=D["site"], s1=S1)
    return D


def data():
    """site_feats.npz -> D (all rows), ok (rows used), F (used rows), y, groups (subgroup masks over used rows)"""
    D = extras(dict(np.load(ROOT / "site_feats.npz")))
    ok = (D["label"] != "-1") & (D["nbi_cls"] != "datacenter")  # bridges only; data centers: dc_model.py
    F = {k: D[k][ok] for k in D}
    y = F["label"].astype(int)
    home = np.isin(F["state"], list(HOME))
    M = matched(F, y)
    groups = {"all": np.ones(len(y), bool), "matched on length + region": np.isin(np.arange(len(y)), M),
              "NY NJ CT PA": home, "rest of US": ~home, "over water": F["trk"][:, 5] >= 0.2, "over land": F["trk"][:, 5] < 0.2,
              "pos = NBI new": (y == 0) | (F["nbi_cls"] == "new"), "pos = reconstr./web": (y == 0) | (F["nbi_cls"] != "new")}
    return D, ok, F, y, groups, M


def main():
    D, ok, F, y, groups, M = data()
    kinds = ["tracker", "logreg", "ae", "s2", "all", "all+naip+s1"]
    res = {k: {g: [] for g in groups} for k in kinds}
    oof = {k: np.zeros((REPEATS, len(y))) for k in kinds}
    for rep in range(REPEATS):
        rng = np.random.default_rng(rep)
        for te in folds(F, rng):
            tr, tei = np.where(~te)[0], np.where(te)[0]
            for k in kinds:
                oof[k][rep, tei] = fit_predict(k, F, y, tr, tei, rep)
        for k in kinds:
            for g, sel in groups.items():
                res[k][g].append(auc(oof[k][rep, sel], y[sel]))
        print("repeat", rep, {k: round(res[k]["all"][-1], 3) for k in kinds}, flush=True)
    # learning curve for the best trained model: subsample the training folds
    best = max(kinds[1:], key=lambda k: np.mean(res[k]["all"]))
    curve, sizes = {}, [25, 50, 100, 200, 400, 700, 1000]
    for n in sizes:
        a = []
        for rep in range(REPEATS):
            rng = np.random.default_rng(100 + rep)
            s = np.zeros(len(y))
            for te in folds(F, rng):
                tr = np.where(~te)[0]
                if n > len(tr):
                    break
                s[te] = fit_predict(best, F, y, rng.choice(tr, n, replace=False), np.where(te)[0], rep)
            else:
                a.append(auc(s, y))
        if a:
            curve[n] = a
    summ = {k: {g: dict(mean=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for g, v in res[k].items()} for k in kinds}
    out = dict(n=dict(sites=int(len(y)), pos=int(y.sum()), neg=int((y == 0).sum()), matched_pairs=int(len(M) // 2)),
               group_sizes={g: [int(y[s].sum()), int((s & (y == 0)).sum())] for g, s in groups.items()},
               auc=summ, best=best, learning_curve={str(n): dict(mean=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for n, v in curve.items()},
               oof_best=dict(site=F["site"].tolist(), y=y.tolist(), score=oof[best].mean(0).round(4).tolist()))
    json.dump(out, open(ROOT.parent / "labels" / "site_eval.json", "w"))
    score_all(D, F, y, oof[best].mean(0), best)
    draw(out, kinds, groups)
    print(json.dumps({k: out[k] for k in ("n", "best", "learning_curve")}), "\n", json.dumps({k: {g: v["mean"] for g, v in summ[k].items()} for k in kinds}, indent=1))


def score_all(D, F, y, oof, best):
    """labels/site_scores.csv: out-of-fold score for labelled sites; for uncertain and flagship sites (never trained on),
    the mean of 5 models fitted on every labelled site. Bands from out-of-fold precision / recall on labelled sites."""
    lab = (D["label"] != "-1") & (D["nbi_cls"] != "datacenter")  # same rows as main(); data centers get full-model (bridge-trained) scores
    G = {k: np.concatenate([F[k], D[k][~lab]]) for k in ("s2", "ae", "trk", "naip", "naipemb", "s1") if k in D}
    yy = np.r_[y, np.zeros((~lab).sum(), int)]
    tr, te = np.arange(len(y)), np.arange(len(y), len(yy))
    s = np.r_[oof, np.mean([fit_predict(best, G, yy, tr, te, seed) for seed in range(5)], 0)]
    o = np.argsort(-oof); tp = np.cumsum(y[o]); prec, rec = tp / np.arange(1, len(y) + 1), tp / y.sum()
    hi = float(oof[o][np.where(prec >= 0.9)[0].max()])  # lowest score that keeps precision >= 90 %
    lo = float(oof[o][np.argmax(rec >= 0.9)])            # score that already catches 90 % of construction sites
    band = np.where(s >= hi, "likely", np.where(s >= lo, "watch", "quiet"))
    import csv
    with open(ROOT.parent / "labels" / "site_scores.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["site", "score", "score_kind", "band", "thr_likely", "thr_watch"])
        for i, site in enumerate(np.r_[F["site"], D["site"][~lab]]):
            w.writerow([site, round(float(s[i]), 3), "out_of_fold" if i < len(y) else "full_model", band[i], round(hi, 3), round(lo, 3)])


def draw(out, kinds, groups):
    col = {"tracker": "#a7aeb9", "logreg": "#59616d", "ae": "#1baa7c", "s2": "#2a78d6", "all": "#eb6834", "all+naip+s1": "#7c3aed"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), dpi=110, gridspec_kw={"width_ratios": [1.6, 1]})
    G = list(groups)
    for j, k in enumerate(kinds):
        m = [out["auc"][k][g]["mean"] for g in G]; e = [out["auc"][k][g]["sd"] for g in G]
        ax[0].errorbar(m, np.arange(len(G)) + (j - 2) * 0.14, xerr=e, fmt="o", ms=5, color=col[k], capsize=2, label=k)
    ax[0].set_yticks(range(len(G)), [f"{g}  ({p}+/{n}-)" for g, (p, n) in zip(G, out["group_sizes"].values())])
    ax[0].invert_yaxis(); ax[0].axvline(0.5, color="#a7aeb9", ls="--", lw=1); ax[0].set_xlim(0.3, 1)
    ax[0].set_xlabel("out-of-fold AUC, 2° map blocks held out (mean ± sd over 5 repeats)"); ax[0].legend(frameon=False, loc="upper left", fontsize=8)
    ax[0].set_title("Site-level classifiers by subgroup", loc="left")
    lc = out["learning_curve"]; n = [int(k) for k in lc]
    ax[1].errorbar(n, [lc[k]["mean"] for k in lc], yerr=[lc[k]["sd"] for k in lc], fmt="o-", color=col[out["best"]], capsize=3)
    ax[1].set_xscale("log"); ax[1].set_xticks(n, [str(v) for v in n]); ax[1].set_ylim(0.4, 1); ax[1].axhline(0.5, color="#a7aeb9", lw=1)
    ax[1].set_xlabel("training sites per fold (log)"); ax[1].set_ylabel("AUC on held-out blocks")
    ax[1].set_title(f"Learning curve, '{out['best']}' model", loc="left")
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(ROOT.parent / "labels" / "site_eval.png"); plt.close(fig)


if __name__ == "__main__":
    main()
