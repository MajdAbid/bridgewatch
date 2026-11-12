"""Data files for the monitoring dashboard -> labels/dashboard/*.json
  sites.json     one row per monitored site: who, where, label, model score and band, outcome against the label, onset near the bridge
  onsets.json    per site and year: hectares of lasting change near the bridge (400 m box) whose onset falls in that year (track.py)
  eval.json      out-of-fold AUC per model and subgroup (site_model.py)
  curve.json     learning curve of the best model
  criteria.json  stakeholder acceptance criteria: target (proposed), measured result, verdict
and the visual evidence per site in dashboard/proof/<site>/:
  strip.jpg      Sentinel-2 true colour, one annual median per year 2016-2026, 400 m box marked
  change.png     latest year with lasting-change pixels coloured by onset year (viridis 2016-2026), 400 m box in white
  raw.png        no model: change between the 2016-18 and 2023-25 medians in units of each pixel's year-to-year spread (magma, 0 to 6);
                 the river corridor (water in some year both before and after) shaded blue
  naip_a.jpg, naip_b.jpg   earliest and latest NAIP aerial photo of the same square, 400 m box marked
  (latest_<date>.jpg and latest.json come from fetch_latest.py; their dates are copied into sites.json;
   activity, status, onset_est, finish_est come from labels/activity.csv, onset_model.py)
Usage: python3 dashboard_data.py   (after site_model.py)"""
import csv, json, re
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw
from matplotlib import colormaps
from fetch_naip import ROOT, SITES
from track_data import YEARS_S2

L = ROOT.parent / "labels"
OUT = L / "dashboard"
HOME = {"NY", "NJ", "CT", "PA"}
C40 = slice(44, 84)


def onset_years(site):
    d = ROOT / site / "track"
    m, doc = np.load(d / "track_maps.npz"), json.load(open(d / "track.json"))
    q = np.array(doc["quarters_used"])
    idx = m["onset_index"][C40, C40][m["lasting"][C40, C40]]
    years = [int(s[:4]) for s in q[idx]]
    return {y: years.count(y) / 100 for y in set(years)}  # 100 px of 10 m = 1 ha


PROOF = ROOT.parent / "dashboard" / "proof"


def rgb(x):  # (13, H, W) L1C TOA*1e4 -> uint8 true colour, same stretch as track.py
    return (np.clip(x[[3, 2, 1]].transpose(1, 2, 0) / 2500, 0, 1) ** 0.7 * 255).astype("uint8")


def box(img, scale, color, width=2):
    ImageDraw.Draw(img).rectangle([44 * scale, 44 * scale, 84 * scale - 1, 84 * scale - 1], outline=color, width=width)
    return img


def proof(site):
    """visual evidence for one site -> list of NAIP dates written (first, last)"""
    d, out = ROOT / site / "track", PROOF / site
    out.mkdir(parents=True, exist_ok=True)
    x = np.load(d / "s2_quarterly.npz")["x"].astype("float32")
    x[x == 0] = np.nan
    years = []
    for i in range(len(YEARS_S2)):
        with np.errstate(all="ignore"):
            a = np.nanmedian(x[4 * i:4 * i + 4], 0)
        years.append(rgb(np.nan_to_num(a)) if np.isfinite(a).mean() > 0.5 else None)
    T, gap = 160, 4
    strip = Image.new("RGB", (len(years) * (T + gap) - gap, T), (128, 128, 128))
    for i, a in enumerate(years):
        if a is not None:
            strip.paste(box(Image.fromarray(a).resize((T, T), Image.NEAREST), T / 128, (255, 255, 255), 1), (i * (T + gap), 0))
    strip.save(out / "strip.jpg", quality=82)
    last = next(a for a in reversed(years) if a is not None)
    m = np.load(d / "track_maps.npz")
    q = json.load(open(d / "track.json"))["quarters_used"]
    yr = np.array([int(v[:4]) + (int(v[-1]) - 1) / 4 for v in q])[m["onset_index"]]
    col = (colormaps["viridis"]((yr - 2016) / 10.75)[..., :3] * 255).astype("uint8")
    img = (last * 0.45).astype("uint8")
    img[m["lasting"]] = col[m["lasting"]]
    box(Image.fromarray(img).resize((384, 384), Image.NEAREST), 3, (255, 255, 255)).save(out / "change.png", optimize=True)
    with np.errstate(all="ignore"):  # model-free lasting change: 2016-18 vs 2023-25 annual medians, in units of each pixel's year-to-year spread
        ann = np.stack([np.nanmedian(x[4 * i:4 * i + 4], 0) for i in range(10)]) / 10000  # 2016..2025
        b = ann[:, [1, 2, 3, 7, 11, 12]]; e, l = b[0:3], b[7:10]
        z = np.sqrt(np.nanmean(((np.nanmean(l, 0) - np.nanmean(e, 0)) / (np.sqrt((np.nanvar(e, 0) + np.nanvar(l, 0)) / 2) + 0.01)) ** 2, 0))
        ndwi = (ann[:, 2] - ann[:, 7]) / (ann[:, 2] + ann[:, 7])
        river = (ndwi[0:3] > 0).any(0) & (ndwi[7:10] > 0).any(0)  # water in some year both before and after
    raw = colormaps["magma"](np.clip(np.nan_to_num(z) / 6, 0, 1))[..., :3]
    raw[river] = raw[river] * 0.55 + np.array([0.13, 0.25, 0.45]) * 0.45  # shade, don't hide: a deck over water is still mostly "water" at 10 m
    box(Image.fromarray((raw * 255).astype("uint8")).resize((384, 384), Image.NEAREST), 3, (255, 255, 255)).save(out / "raw.png", optimize=True)
    naips = sorted(d.glob("naip_*.png"))
    dates = []
    for tag, f in zip("ab", [naips[0], naips[-1]] if naips else []):
        box(Image.open(f).convert("RGB").resize((480, 480), Image.LANCZOS), 480 / 128, (255, 214, 0)).save(out / f"naip_{tag}.jpg", quality=80)
        dates.append(re.search(r"naip_(.*)\.png", f.name).group(1))
    return dates


def latest(site):  # from fetch_latest.py: newest clear Sentinel-2 dates and the year-earlier comparison
    f = PROOF / site / "latest.json"
    j = json.load(open(f)) if f.exists() else {}
    return dict(latest_date=(j.get("dates") or [None])[0], latest_dates=j.get("dates", []), latest_year_before=j.get("year_before"), latest_checked=j.get("checked"))


def activity(r):  # from onset_model.py: per-year P(construction active), onset / finish years and the operating status
    if not r:
        return dict(activity=None, status=None, onset_est=None, finish_est=None)
    return dict(activity=[float(r[f"p{t}"]) for t in range(2016, 2027)], status=r["status"],
                onset_est=int(r["onset"]) if r["onset"] else None, finish_est=int(r["finish"]) if r["finish"] else None)


def main():
    OUT.mkdir(exist_ok=True)
    nbi = {r["site"]: r for r in csv.DictReader(open(L / "bridge_labels.csv"))}
    dcs = {r["site"]: r for r in csv.DictReader(open(L / "datacenters.csv"))} if (L / "datacenters.csv").exists() else {}
    acts = {r["site"]: r for r in csv.DictReader(open(L / "activity.csv"))} if (L / "activity.csv").exists() else {}
    tl = json.load(open(L / "timelines.json"))["sites"]
    feats = np.load(ROOT / "site_feats.npz")
    water = dict(zip(feats["site"], feats["trk"][:, 5]))
    sites, onsets = [], []
    scores = list(csv.DictReader(open(L / "site_scores.csv")))
    with Pool(6) as pool:
        naip = dict(zip([r["site"] for r in scores], pool.map(proof, [r["site"] for r in scores])))
    for s in scores:
        n, score = s["site"], float(s["score"])
        if n in nbi:
            r = nbi[n]
            truth = {"1": "construction", "0": "no construction", "-1": "uncertain"}[r["label"]]
            group = "Tristate bridge" if r["state"] in HOME else "US bridge"
            name, state, start, end, src = r["name"], r["state"], r["start"], r["end"], r["sources"].split(" ")[0]
            kind = {"new": "new bridge", "reconstructed": "reconstruction", "stable": "no recorded work"}[r["nbi_cls"]]
            length = round(float(r["length_m"]))
        elif n in dcs:
            r = dcs[n]
            truth = {"new": "construction", "stable": "no construction", "mixed": "uncertain"}[r["cls"]]
            group, name, state, kind, length = "Data center (pilot)", r["name"] or r["operator"] or "Data center", "VA", "data center", None
            start, end, src = r["dw_year"] or "", "", "Dynamic World built 2016 vs 2025"
        else:
            t = tl[n]
            truth = "construction" if t["active"] else "no construction"
            group, name, state, kind, length = "Flagship project", t["project"].split(",")[0], "", "project", None
            act = t["active"][0] if t["active"] else {}
            start, end = act.get("start") or "", act.get("end") or ""
            src = next((m["source"] for m in t["milestones"] if m.get("source")), "")
        on = onset_years(n)
        for y, ha in sorted(on.items()):
            onsets.append(dict(site=n, year=y, ha=round(ha, 2)))
        main_onset = max(on, key=on.get) if on else None
        outcome = ("detected" if s["band"] == "likely" else "missed" if s["band"] == "quiet" else "watch") if truth == "construction" else \
                  ("false alarm" if s["band"] == "likely" else "correctly quiet" if s["band"] == "quiet" else "watch") if truth == "no construction" else "unlabelled"
        sites.append(dict(site=n, name=name, group=group, state=state, kind=kind, length_m=length, lat=SITES[n][0], lon=SITES[n][1], truth=truth, start=start, end=end, source=src,
                          score=score, score_kind=s["score_kind"], band=s["band"], outcome=outcome, over_water=bool(water.get(n, 0) >= 0.2),
                          box_change_ha=round(sum(on.values()), 2), main_onset_year=main_onset,
                          naip_first=naip[n][0] if naip[n] else None, naip_last=naip[n][-1] if naip[n] else None, **latest(n), **activity(acts.get(n))))
    for x, r in zip(sites, scores):  # production status (monitor.py) overrides the activity model's own
        x["status"] = r.get("status") or x["status"]
        x["s1_recent"] = float(r["s1_recent"]) if r.get("s1_recent") else None
    ev = json.load(open(L / "site_eval.json"))
    evrows = [dict(model=k, group=g, auc=v["mean"], sd=v["sd"], n_pos=ev["group_sizes"][g][0], n_neg=ev["group_sizes"][g][1])
              for k, gs in ev["auc"].items() for g, v in gs.items()]
    curve = [dict(train_sites=int(n), auc=v["mean"], sd=v["sd"]) for n, v in ev["learning_curve"].items()]

    # criteria: measured from the rows above
    lab = [x for x in sites if x["group"] in ("Tristate bridge", "US bridge") and x["truth"] in ("construction", "no construction")]
    def prec_at_recall(rows, r=0.8):
        rows = sorted(rows, key=lambda x: -x["score"]); y = np.array([x["truth"] == "construction" for x in rows])
        tp = np.cumsum(y); k = int(np.argmax(tp / y.sum() >= r)); return float(tp[k] / (k + 1)), float(y.mean())
    p_home, base_home = prec_at_recall([x for x in lab if x["group"] == "Tristate bridge"])
    flag = [x for x in sites if x["group"] == "Flagship project" and x["truth"] == "construction"]
    on = lambda x: x["onset_est"] or x["main_onset_year"]  # activity model's onset, else track.py's rule
    dated = [x for x in lab if x["truth"] == "construction" and x["start"][:4].isdigit() and on(x)]
    within = np.mean([abs(on(x) - int(x["start"][:4])) <= 1 for x in dated])
    ended = [x for x in lab if x["truth"] == "construction" and x["end"][:4].isdigit() and x["finish_est"]]
    within_end = np.mean([abs(x["finish_est"] - int(x["end"][:4])) <= 1 for x in ended])
    mon = json.load(open(L / "monitor_eval.json")) if (L / "monitor_eval.json").exists() else None  # production scorer (monitor.py)
    A = (lambda g: mon["auc"][g]) if mon else (lambda g: ev["auc"][ev["best"]][g]["mean"])
    src = "monitor.py production score" if mon else "site_model.py"
    criteria = [
        ("New or replaced bridges are told apart from quiet bridges", "AUC", 0.85, A("pos = NBI new"), f"{src}, positives = NBI new"),
        ("Holds when bridges are matched on length and region", "AUC", 0.75, A("matched on length + region"), f"{src}, length-matched pairs"),
        ("Works in the client's region (NY NJ CT PA)", "AUC", 0.75, A("NY NJ CT PA"), f"{src}, tristate bridges"),
        ("Rehabilitation work is detected", "AUC", 0.70, A("pos = reconstr./web"), f"{src}, positives = reconstructions"),
        ("Tristate flags are mostly real at 80 % recall", "precision", 0.60, p_home, f"out-of-fold scores, base rate {base_home:.0%}"),
        ("Flagship projects under construction are flagged (likely or watch)", "share", 0.80,
         np.mean([x["band"] != "quiet" for x in flag]), f"{len(flag)} projects with construction in their timelines"),
        ("Onset year within 1 year of the reported start", "share", 0.70, float(within), f"{len(dated)} dated positives, activity-model onset (onset_model.py)"),
        ("Completion year within 1 year of the reported end (added 2026-10-27)", "share", 0.70, float(within_end), f"{len(ended)} positives with a reported end year"),
    ]
    crit = [dict(id=i, criterion=c, metric=m, target=t, result=round(float(r), 3), verdict="met" if r >= t else "not met", evidence=e)
            for i, (c, m, t, r, e) in enumerate(criteria, 1)]
    for name, rows in (("sites", sites), ("onsets", onsets), ("eval", evrows), ("curve", curve), ("criteria", crit)):
        json.dump(rows, open(OUT / f"{name}.json", "w"))
    print(len(sites), "sites", len(onsets), "onset rows"); print(json.dumps(crit, indent=0))


if __name__ == "__main__":
    main()
