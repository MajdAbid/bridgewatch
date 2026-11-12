"""Data-center pilot evaluation (Northern Virginia, labels/datacenters.csv; label from Dynamic World, see dc_sites.py).
All sites sit in one 2-degree block, so folds hold out 0.05-degree (~5 km) blocks instead. AUC out-of-fold, 5 folds x 5 repeats:
  tracker        no training: lasting-change area in the 400 m box
  bridge model   site_model.py's best model trained on bridges only, applied unchanged (labels/site_scores.csv)
  dc only        same head trained on the other data-center folds
  bridges + dc   same head trained on every bridge + the other data-center folds
Also: onset year near the box (track.py) against the Dynamic World year and the OSM start_date.
Writes labels/dc_eval.json. Usage: <venv>/bin/python dc_model.py (after site_features.py and site_model.py)"""
import csv, json
import numpy as np
from fetch_naip import ROOT
from site_model import auc, fit_predict, FOLDS, REPEATS
from dashboard_data import onset_years

L = ROOT.parent / "labels"


def main():
    D = np.load(ROOT / "site_feats.npz")
    dc = (D["nbi_cls"] == "datacenter") & (D["label"] != "-1")
    br = (D["nbi_cls"] != "datacenter") & (D["nbi_cls"] != "project") & (D["label"] != "-1")
    idx = np.r_[np.where(br)[0], np.where(dc)[0]]
    F = {k: D[k][idx] for k in ("s2", "ae", "trk")}
    y, nb = D["label"][idx].astype(int), br.sum()
    d = np.arange(nb, len(y))  # data-center rows
    blk = np.array([f"{round(float(a) / .05)}_{round(float(b) / .05)}" for a, b in zip(D["lat"][idx][d], D["lon"][idx][d])])
    zs = {r["site"]: float(r["score"]) for r in csv.DictReader(open(L / "site_scores.csv"))}
    res = {"tracker": [auc(F["trk"][d, 0], y[d])] * REPEATS, "bridge model": [auc(np.array([zs[s] for s in D["site"][idx][d]]), y[d])] * REPEATS,
           "dc only": [], "bridges + dc": []}
    for rep in range(REPEATS):
        u = np.random.default_rng(rep).permutation(np.unique(blk))
        s = {k: np.zeros(len(d)) for k in ("dc only", "bridges + dc")}
        for k in range(FOLDS):
            te = np.isin(blk, u[k::FOLDS])
            s["dc only"][te] = fit_predict("all", F, y, d[~te], d[te], rep)
            s["bridges + dc"][te] = fit_predict("all", F, y, np.r_[np.arange(nb), d[~te]], d[te], rep)
        for k in s:
            res[k].append(auc(s[k], y[d]))
    out = dict(n=dict(pos=int(y[d].sum()), neg=int((y[d] == 0).sum()), blocks=int(len(np.unique(blk)))),
               auc={k: dict(mean=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for k, v in res.items()})
    on = []  # onset: main lasting-change year in the box vs Dynamic World / OSM years, construction sites only
    for r in csv.DictReader(open(L / "datacenters.csv")):
        if r["cls"] == "new" and (ROOT / r["site"] / "track" / "track.json").exists():
            o = onset_years(r["site"])
            on.append(dict(site=r["site"], onset=max(o, key=o.get) if o else None, dw_year=int(r["dw_year"]), osm=r["osm_start"][:4]))
    got = [x for x in on if x["onset"]]
    # dw_year is the first of 2019/2022/2025 with built > 0.5, so the true onset lies in (dw_year - 3, dw_year]
    out["onset"] = dict(n=len(on), with_onset=len(got), within_dw_window=sum(x["dw_year"] - 3 < x["onset"] <= x["dw_year"] for x in got),
                        osm_dated=[x for x in got if x["osm"].isdigit()])
    json.dump(out, open(L / "dc_eval.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
