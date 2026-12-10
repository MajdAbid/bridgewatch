"""One portable file: data/projectwatch.csv, one row per monitored site with its labels and the model's outputs.
  kind = bridge             1,592 NBI bridges (labels/bridges.csv + bridge_labels.csv): the benchmark
         reference project  30 large New York-area projects with press-release timelines (labels/timelines.json)
         data center        119 Northern Virginia data centers, labelled from Dynamic World (labels/datacenters.csv)
Only the standard library. Column meanings are in README.md (Data). Usage: python3 export_csv.py"""
import csv, json, re
from pathlib import Path
from fetch_naip import SITES

L, OUT = Path(__file__).parent / "labels", Path(__file__).parent / "data" / "projectwatch.csv"
YEARS = range(2016, 2027)
COLS = ["site", "kind", "name", "state", "lat", "lon", "cv_block", "label", "label_source", "work_type", "start", "end", "confidence",
        "sources", "length_m", "carries", "crosses", "year_built", "year_reconstructed", "nbi_class", "has_imagery",
        "score", "band", "status", "onset", "finish"] + [f"p_active_{y}" for y in YEARS]


def rows(f):
    return {r["site"]: r for r in csv.DictReader(open(L / f))}


def urls(text):
    return " | ".join(re.split(r"\s+(?=https?://)", text.strip())) if text.strip() else ""


def bridges():
    nbi = rows("bridges.csv")
    for s, b in rows("bridge_labels.csv").items():
        n = nbi.get(s, {})
        yield dict(site=s, kind="bridge", name=b["name"], state=b["state"], lat=b["lat"], lon=b["lon"],
                   label={"1": "construction", "0": "none", "-1": "uncertain"}[b["label"]], label_source=b["label_source"],
                   work_type=b["work_type"], start=b["start"], end=b["end"], confidence=b["confidence"], sources=urls(b["sources"]),
                   length_m=b["length_m"], carries=n.get("carries", "").strip(), crosses=n.get("crosses", "").strip(),
                   year_built=b["year_built"], year_reconstructed=b["year_reconstructed"], nbi_class=b["nbi_cls"])


def reference():
    for s, v in json.load(open(L / "timelines.json"))["sites"].items():
        act = v.get("active") or []
        yield dict(site=s, kind="reference project", name=v["project"], lat=SITES[s][0], lon=SITES[s][1],
                   label="construction" if act else "none", label_source="press releases", confidence=v["confidence"],
                   start=act[0]["start"] if act else "", end=(act[-1]["end"] or "") if act else "",
                   sources=" | ".join(dict.fromkeys(m["source"] for m in v["milestones"] if m.get("source"))))


def datacenters():
    for s, r in rows("datacenters.csv").items():
        yield dict(site=s, kind="data center", name=r["name"], state=r["state"], lat=r["lat"], lon=r["lon"],
                   label={"new": "construction", "stable": "none", "mixed": "uncertain"}[r["cls"]], label_source="dynamic_world")


def main():
    sc, act = rows("site_scores.csv"), rows("activity.csv")
    OUT.parent.mkdir(exist_ok=True)
    n = 0
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, COLS, restval=""); w.writeheader()
        for r in (*bridges(), *reference(), *datacenters()):
            s, c, a = r["site"], sc.get(r["site"], {}), act.get(r["site"], {})
            r.update(cv_block=f"{int(float(r['lat']) // 2)}_{int(float(r['lon']) // 2)}", has_imagery=int(s in sc),
                     score=c.get("score", ""), band=c.get("band", ""), status=c.get("status", ""), onset=a.get("onset", ""),
                     finish=a.get("finish", ""), **{f"p_active_{y}": a.get(f"p{y}", "") for y in YEARS})
            w.writerow(r); n += 1
    print(OUT, n, "rows")


if __name__ == "__main__":
    main()
