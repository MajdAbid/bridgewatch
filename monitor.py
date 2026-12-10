"""Production scorer: one construction score and operating status per site, from the two adopted models.
  detector   site_model.py best variant (all+naip+s1: S2 + AlphaEarth + tracker + NAIP + Sentinel-1), labels/site_scores.csv
  activity   onset_model.py per-year P(active), labels/activity.csv (gives onset, finish and status)
final score = 0.75 x rank(detector) + 0.25 x rank(activity score)   (weight picked from 0 / 0.25 / 0.5 on out-of-fold scores)
Labelled bridges carry out-of-fold scores, everything else full-model scores. Bands from out-of-fold precision / recall:
likely = precision >= 90 %, watch = catches 90 % of known construction, quiet below.
Operating status (the activity model alone almost never says "active now": hardly any labelled site was active in 2025-26):
  active        Sentinel-1 recent change (recent.py) >= the 90th percentile of known-quiet bridges, or P(active) >= 0.5 in 2025/2026
  started recently  active, and no activity before 2025;   active now  active with earlier activity
  completed     some year >= 0.5 before, not active;      quiet  otherwise
Rewrites labels/site_scores.csv (adds detector, activity, status, s1_recent) and writes labels/monitor_eval.json
(includes the status check against the 30 flagship timelines and against bridges whose work ended >= 2025 vs <= 2022).
Usage: <venv>/bin/python monitor.py   (after site_model.py and onset_model.py)"""
import csv, json
import numpy as np
from fetch_naip import ROOT
from site_model import auc, data
from experiments import prec_at_rec, rec_at_prec

L = ROOT.parent / "labels"
W = 0.25


def status_check(sites, active):
    """'active' against two references no model trained on: flagship timelines (ongoing = an active period without end or ending
    >= 2026) and labelled bridges whose reported work ended >= 2025 (ongoing) vs <= 2022 (finished)"""
    a = dict(zip(sites, active))
    tl = json.load(open(L / "timelines.json"))["sites"]
    fl = [(n, any(x.get("end") in (None, "") or str(x.get("end"))[:4] >= "2026" for x in t["active"])) for n, t in tl.items()]
    br = [(r["site"], int(r["end"][:4]) >= 2025) for r in csv.DictReader(open(L / "bridge_labels.csv"))
          if r["label"] == "1" and r["end"][:4].isdigit() and (int(r["end"][:4]) >= 2025 or int(r["end"][:4]) <= 2022)]
    out = {}
    for name, ref in (("flagship", fl), ("bridges", br)):
        y = np.array([v for n, v in ref if n in a]); p = np.array([a[n] for n, v in ref if n in a])
        out[name] = dict(ongoing=int(y.sum()), finished=int((~y).sum()), recall=round(float(p[y].mean()), 3),
                         false_alarm=round(float(p[~y].mean()), 3), precision=round(float(y[p].mean()), 3) if p.any() else None)
    return out


def final_score(a, b):  # a = detector scores, b = activity scores; ranks put both on the same 0-1 scale
    r = lambda v: v.argsort().argsort() / (len(v) - 1)
    return (1 - W) * r(a) + W * r(b)


def main():
    D, ok, F, y, groups, _ = data()
    det = {r["site"]: r for r in csv.DictReader(open(L / "site_scores.csv"))}
    act = {r["site"]: r for r in csv.DictReader(open(L / "activity.csv"))}
    sites = [s for s in D["site"] if s in det and s in act]
    a = np.array([float(det[s].get("detector") or det[s]["score"]) for s in sites])
    b = np.array([float(act[s]["score"]) for s in sites])
    score = final_score(a, b)
    idx = {s: i for i, s in enumerate(sites)}
    lab = np.array([idx[s] for s in F["site"]])
    oof = score[lab]
    o = np.argsort(-oof); tp = np.cumsum(y[o]); prec, rec = tp / np.arange(1, len(y) + 1), tp / y.sum()
    hi, lo = float(oof[o][np.where(prec >= 0.9)[0].max()]), float(oof[o][np.argmax(rec >= 0.9)])
    rc = {r["site"]: float(r["s1_recent"]) for r in csv.DictReader(open(L / "recent.csv"))}
    s1r = np.nan_to_num(np.array([rc.get(s, np.nan) for s in sites]))
    T = float(np.percentile(s1r[lab][y == 0], 90))
    P = np.array([[float(act[s][f"p{t}"]) for t in range(2016, 2027)] for s in sites])
    active = (s1r >= T) | (P[:, -2:].max(1) >= 0.5)
    past = (P[:, :-2] >= 0.5).any(1)
    status = np.where(active, np.where(past, "active now", "started recently"), np.where(P.max(1) >= 0.5, "completed", "quiet"))
    with open(L / "site_scores.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["site", "score", "score_kind", "band", "thr_likely", "thr_watch", "detector", "activity", "status", "s1_recent"])
        for i, s in enumerate(sites):
            band = "likely" if score[i] >= hi else "watch" if score[i] >= lo else "quiet"
            w.writerow([s, round(float(score[i]), 4), det[s]["score_kind"], band, round(hi, 4), round(lo, 4), round(float(a[i]), 3), round(float(b[i]), 3), status[i], round(float(s1r[i]), 3)])
    h = groups["NY NJ CT PA"]
    out = dict(weights=dict(detector=1 - W, activity=W), auc={g: round(auc(oof[m], y[m]), 3) for g, m in groups.items()},
               auc_detector_only={g: round(auc(a[lab][m], y[m]), 3) for g, m in groups.items()},
               ops={"prec@80rec_all": round(prec_at_rec(oof, y), 3), "prec@80rec_tristate": round(prec_at_rec(oof[h], y[h]), 3),
                    "rec@90prec_all": round(rec_at_prec(oof, y), 3), "base_rate_tristate": round(float(y[h].mean()), 3)},
               thresholds=dict(likely=hi, watch=lo, s1_recent=T), n_sites=len(sites), status_check=status_check(sites, active))
    json.dump(out, open(L / "monitor_eval.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
