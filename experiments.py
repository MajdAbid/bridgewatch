"""Experiment harness: grade model variants on the same bridges, folds (2-degree blocks, 5 folds x 5 repeats) and subgroups
as site_model.py, and append the result to labels/experiments.json (one entry per variant, newest wins).
Per variant: out-of-fold AUC per subgroup, plus the operating numbers a monitoring desk would use:
  prec@80rec_all / _tristate   share of flagged sites that are real when 80 % of construction sites are flagged
  rec@90prec_all               share of construction sites caught while 9 in 10 flags are real
Usage: <venv>/bin/python experiments.py <variant> [...] [--note "hypothesis"]   (variants: see site_model.fit_predict, e.g. all all+naip all+s1)"""
import json, sys, time
import numpy as np
from fetch_naip import ROOT
from site_model import auc, data, fit_predict, folds, REPEATS

LOG = ROOT.parent / "labels" / "experiments.json"


def prec_at_rec(s, y, r=0.8):
    o = np.argsort(-s); tp = np.cumsum(y[o]); k = int(np.argmax(tp / y.sum() >= r))
    return float(tp[k] / (k + 1))


def rec_at_prec(s, y, p=0.9):
    o = np.argsort(-s); tp = np.cumsum(y[o]); ok = np.where(tp / np.arange(1, len(y) + 1) >= p)[0]
    return float(tp[ok.max()] / y.sum()) if len(ok) else 0.0


def evaluate(kind, F, y, groups):
    res, ops, oof = {g: [] for g in groups}, {"prec@80rec_all": [], "prec@80rec_tristate": [], "rec@90prec_all": []}, []
    home = groups["NY NJ CT PA"]
    for rep in range(REPEATS):
        s = np.zeros(len(y))
        for te in folds(F, np.random.default_rng(rep)):
            s[te] = fit_predict(kind, F, y, np.where(~te)[0], np.where(te)[0], rep)
        for g, sel in groups.items():
            res[g].append(auc(s[sel], y[sel]))
        ops["prec@80rec_all"].append(prec_at_rec(s, y)); ops["prec@80rec_tristate"].append(prec_at_rec(s[home], y[home]))
        ops["rec@90prec_all"].append(rec_at_prec(s, y)); oof.append(s)
    m = lambda v: dict(mean=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3))
    return {g: m(v) for g, v in res.items()}, {k: m(v) for k, v in ops.items()}, np.mean(oof, 0)


def main():
    args, note = sys.argv[1:], ""
    if "--note" in args:
        i = args.index("--note"); note = args[i + 1]; args = args[:i] + args[i + 2:]
    D, ok, F, y, groups, _ = data()
    log = json.load(open(LOG)) if LOG.exists() else {}
    for kind in args:
        t = time.time()
        a, o, oof = evaluate(kind, F, y, groups)
        log[kind] = dict(auc=a, ops=o, note=note, n=int(len(y)), seconds=round(time.time() - t), when=time.strftime("%Y-%m-%d %H:%M"))
        np.save(ROOT.parent / "labels" / f"oof_{kind.replace('+', '_')}.npy", oof)
        json.dump(log, open(LOG, "w"), indent=1)
        print(f"{kind:18s}", " ".join(f"{g[:12]}={v['mean']:.3f}" for g, v in a.items()), "|", " ".join(f"{k}={v['mean']:.2f}" for k, v in o.items()), flush=True)


if __name__ == "__main__":
    main()
