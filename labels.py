"""Quarterly construction labels from labels/timelines.json, and a first check of the tracker against them.
  labels/quarterly.csv   site, quarter, state  (-1 unknown, 0 no work yet / no project, 1 construction active, 2 finished)
Check: share of the tracker's lasting-change area whose onset falls in an active quarter (+-1 quarter),
against the share expected by chance (fraction of quarters that are active).
Usage: python3 labels.py"""
import csv, json
from collections import Counter
import numpy as np
from fetch_naip import ROOT
from track_data import YEARS_S2

L = ROOT.parent / "labels"
QS = [f"{y}Q{q}" for y in YEARS_S2 for q in range(1, 5) if f"{y}Q{q}" <= "2026Q3"]


def q(date):  # "2019", "2019-06", "2019-06-14" -> "2019Q2" (year-only -> Q1 for starts)
    return f"{date[:4]}Q{(int(date[5:7]) - 1) // 3 + 1}" if len(date) >= 7 else f"{date[:4]}Q1"


def states(active):
    s = [0] * len(QS)
    for a in active:
        lo = q(a["start"]) if a["start"] else None
        hi = q(a["end"]) if a["end"] else "9999Q9"
        if a["end"] and len(a["end"]) == 4:
            hi = f"{a['end']}Q4"
        for i, k in enumerate(QS):
            if (lo is None or k >= lo) and k <= hi:
                s[i] = 1 if lo else -1  # unknown start: can't say when work began
            elif k > hi and s[i] == 0:
                s[i] = 2
    return s


THR_HA = 0.5  # predicted "active" if at least this area passes the step test in that quarter (fixed before looking)
OK = slice(2, len(QS) - 1)  # the step test needs >= 2 quarters on each side: 2016Q3 .. 2026Q2


def evaluate(T):
    """Quarter-level true vs predicted construction activity -> labels/eval.json (also feeds the report)."""
    sites, pool = {}, []
    for site, t in T.items():
        s = states(t["active"])
        a = [v / 1e4 for v in json.load(open(ROOT / site / "track" / "track.json"))["new_lasting_change_m2_by_quarter"].values()]
        sites[site] = dict(conf=t["confidence"], project=t["project"], note=t.get("note", ""), label=s, step_ha=[round(v, 2) for v in a],
                           milestones=[dict(q=q(m["date"]), **{k: m[k] for k in ("date", "kind", "event", "source")}) for m in t["milestones"]])
        if t["confidence"] != "low":
            pool += [(s[i], a[i]) for i in range(len(QS))[OK] if s[i] >= 0]

    def pr(thr):
        tp = sum(l == 1 and v >= thr for l, v in pool); fp = sum(l != 1 and v >= thr for l, v in pool)
        fn = sum(l == 1 and v < thr for l, v in pool); tn = len(pool) - tp - fp - fn
        return dict(thr=thr, tp=tp, fp=fp, fn=fn, tn=tn, precision=round(tp / max(tp + fp, 1), 3), recall=round(tp / max(tp + fn, 1), 3))
    sweep = [pr(t) for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5)]
    json.dump(dict(quarters=QS, eval_slice=[OK.start, OK.stop], thr_ha=THR_HA, at_thr=pr(THR_HA), sweep=sweep, sites=sites),
              open(L / "eval.json", "w"))
    m = pr(THR_HA)
    print(f"quarter-level, high+medium sites, thr {THR_HA} ha: precision {m['precision']} recall {m['recall']}  (tp {m['tp']} fp {m['fp']} fn {m['fn']} tn {m['tn']})")


def main():
    T = json.load(open(L / "timelines.json"))["sites"]
    rows, report = [], []
    for site, t in T.items():
        s = states(t["active"])
        rows += [(site, k, v) for k, v in zip(QS, s)]
        m = np.load(ROOT / site / "track" / "track_maps.npz")  # one onset per lasting pixel (the strongest step)
        tr = Counter(QS[i] for i in m["onset_index"][m["lasting"]])
        tr = {k: v * 100 for k, v in tr.items()}  # 10 m pixels -> m2
        tot = sum(tr.values()) / 1e4
        near = [any(s[j] == 1 for j in range(max(0, i - 1), min(len(QS), i + 2))) for i in range(len(QS))]
        hit = sum(v for k, v in tr.items() if k in QS and near[QS.index(k)]) / 1e4
        report.append((site, t["confidence"], sum(x == 1 for x in s), tot, hit, sum(near) / len(QS)))
    with open(L / "quarterly.csv", "w", newline="") as f:
        csv.writer(f).writerows([("site", "quarter", "state")] + rows)

    print(f"{'site':28} conf    activeQ  tracker_ha  in_active  chance")
    for site, conf, na, tot, hit, ch in sorted(report, key=lambda r: -r[3]):
        share = f"{100 * hit / tot:5.0f} %" if tot else "    -  "
        print(f"{site:28} {conf:7} {na:6}  {tot:9.1f}  {share}  {100 * ch:5.0f} %")
    evaluate(T)
    proj = [r for r in report if r[2]]
    none = [r for r in report if not r[2] and r[0] != "fresh_kills_park"]
    print(f"\nsites with construction in window: {len(proj)}; tracker area in active quarters "
          f"{sum(r[4] for r in proj):.1f} of {sum(r[3] for r in proj):.1f} ha "
          f"({100 * sum(r[4] for r in proj) / sum(r[3] for r in proj):.0f} %), chance {100 * sum(r[5] * r[3] for r in proj) / sum(r[3] for r in proj):.0f} %")
    print(f"sites with no construction in window: {len(none)}; tracker area {sum(r[3] for r in none):.1f} ha "
          f"({', '.join(f'{r[0]} {r[3]:.1f}' for r in none)})")


if __name__ == "__main__":
    main()
