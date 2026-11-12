"""90 % bootstrap intervals for the headline numbers of the production score (monitor.py) and the status checks.
Resamples labelled bridges with replacement within each class (2,000 draws). Sites, not map blocks, are resampled, so the
intervals ignore spatial correlation and are, if anything, too narrow. Also recomputes onset/finish within 1 year from
labels/activity.csv and the radar-only alert counts. Writes labels/ci.json. Usage: <venv>/bin/python bootstrap_ci.py"""
import csv, json
import numpy as np
from site_model import auc, data
from experiments import prec_at_rec, rec_at_prec
from monitor import L, W, status_check

rng = np.random.default_rng(0)
N = 2000


def ci(f, idx_groups):  # f(sample indices) -> value; resample within each index group
    v = [f(np.concatenate([rng.choice(g, len(g)) for g in idx_groups])) for _ in range(N)]
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)]


def prop(k, n):  # point and 90 % bootstrap interval of k successes out of n
    v = rng.binomial(n, k / n, N) / n
    return dict(k=int(k), n=int(n), value=round(k / n, 3), ci90=[round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)])


def main():
    D, ok, F, y, groups, _ = data()
    det = {r["site"]: r for r in csv.DictReader(open(L / "site_scores.csv"))}
    act = {r["site"]: r for r in csv.DictReader(open(L / "activity.csv"))}
    sites = [s for s in D["site"] if s in det and s in act]
    idx = {s: i for i, s in enumerate(sites)}
    a = np.array([float(det[s]["detector"]) for s in sites]); b = np.array([float(act[s]["score"]) for s in sites])
    r = lambda v: v.argsort().argsort() / (len(v) - 1)
    oof = ((1 - W) * r(a) + W * r(b))[[idx[s] for s in F["site"]]]
    out = {"auc": {}, "ops": {}}
    for g in ("all", "matched on length + region", "NY NJ CT PA", "pos = NBI new", "pos = reconstr./web"):
        m = np.where(groups[g])[0]
        out["auc"][g] = dict(value=round(auc(oof[m], y[m]), 3), ci90=ci(lambda i: auc(oof[i], y[i]), [m[y[m] == 0], m[y[m] == 1]]), n=len(m))
    al, h = np.arange(len(y)), np.where(groups["NY NJ CT PA"])[0]
    out["ops"]["rec@90prec_all"] = dict(value=round(rec_at_prec(oof, y), 3), ci90=ci(lambda i: rec_at_prec(oof[i], y[i]), [al[y == 0], al[y == 1]]))
    out["ops"]["prec@80rec_all"] = dict(value=round(prec_at_rec(oof, y), 3), ci90=ci(lambda i: prec_at_rec(oof[i], y[i]), [al[y == 0], al[y == 1]]))
    out["ops"]["prec@80rec_NY NJ CT PA"] = dict(value=round(prec_at_rec(oof[h], y[h]), 3), ci90=ci(lambda i: prec_at_rec(oof[i], y[i]), [h[y[h] == 0], h[y[h] == 1]]),
                                                base_rate=round(float(y[h].mean()), 3), n=len(h))
    # dates: activity.csv out-of-fold onset / finish against the reported start / end year of labelled positives
    lab = {r["site"]: r for r in csv.DictReader(open(L / "bridge_labels.csv"))}
    on, fin = [], []
    for s in F["site"][y == 1]:
        A, R = act[s], lab[s]
        if A["onset"] and R["start"][:4].isdigit(): on.append(abs(int(A["onset"]) - int(R["start"][:4])) <= 1)
        if A["finish"] and R["end"][:4].isdigit(): fin.append(abs(int(A["finish"]) - int(R["end"][:4])) <= 1)
    out["onset_within_1y"], out["finish_within_1y"] = prop(sum(on), len(on)), prop(sum(fin), len(fin))
    # status checks: combined status (radar alert OR activity model) as shipped, and the radar alert alone
    T = float(json.load(open(L / "monitor_eval.json"))["thresholds"]["s1_recent"])
    rc = {r["site"]: float(r["s1_recent"]) for r in csv.DictReader(open(L / "recent.csv"))}
    P = np.array([[float(act[s][f"p{t}"]) for t in range(2016, 2027)] for s in sites])
    radar = np.nan_to_num(np.array([rc.get(s, np.nan) for s in sites])) >= T
    for name, active in (("combined", radar | (P[:, -2:].max(1) >= 0.5)), ("radar_only", radar)):
        sc = status_check(sites, active)
        out[f"status_{name}"] = {k: dict(recall=prop(round(v["recall"] * v["ongoing"]), v["ongoing"]),
                                         false_alarm=prop(round(v["false_alarm"] * v["finished"]), v["finished"])) for k, v in sc.items()}
    json.dump(out, open(L / "ci.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
