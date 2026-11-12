"""Data-center sites (pilot: Northern Virginia) -> labels/datacenters.csv (also loaded into fetch_naip.SITES).
Sources: labels/dc/osm_dc.json  OpenStreetMap telecom|building=data_center, US bbox (Overpass, `out tags center`)
         labels/dc/dw_built.json Dynamic World 'built' probability, Apr-Oct median, mean in a 120 m circle, 2016/2019/2022/2025
cls  new     built < 0.3 in 2016 and > 0.5 in 2025 (built during the window); dw_year = first of 2019/2022/2025 above 0.5
     stable  built > 0.5 already in 2016
     mixed   anything else
One site per 400 m (the monitored box): new first, then stable, then mixed.
Usage: python3 dc_sites.py"""
import csv, json, math
from collections import Counter
from pathlib import Path

L = Path(__file__).parent / "labels"
BOX = (38.7, 39.2, -77.7, -77.2)  # lat0 lat1 lon0 lon1: Loudoun, Prince William, Fairfax
SEP_KM = 0.4


def main():
    tags = {x["type"][0] + str(x["id"]): (x.get("center", x), x.get("tags", {})) for x in json.load(open(L / "dc" / "osm_dc.json"))["elements"]}
    rows = []
    for o in json.load(open(L / "dc" / "dw_built.json")):
        (c, t), b = tags[o["id"]], [o.get(f"b{y}") for y in (2016, 2019, 2022, 2025)]
        if None in b or not (BOX[0] < c["lat"] < BOX[1] and BOX[2] < c["lon"] < BOX[3]):
            continue
        cls = "new" if b[0] < 0.3 and b[3] > 0.5 else "stable" if b[0] > 0.5 else "mixed"
        rows.append(dict(site=f"dc_{o['id']}", state="VA", cls=cls, lat=round(c["lat"], 5), lon=round(c["lon"], 5),
                         name=t.get("name", ""), operator=t.get("operator", ""), osm_start=t.get("start_date", ""),
                         dw_year=next((y for y, v in zip((2019, 2022, 2025), b[1:]) if v > 0.5), "") if cls == "new" else "",
                         **{f"dw{y}": round(v, 2) for y, v in zip((2016, 2019, 2022, 2025), b)}))
    keep = []
    for r in sorted(rows, key=lambda r: ["new", "stable", "mixed"].index(r["cls"])):
        if all(math.hypot((r["lat"] - k["lat"]) * 111, (r["lon"] - k["lon"]) * 111 * math.cos(math.radians(r["lat"]))) >= SEP_KM for k in keep):
            keep.append(r)
    with open(L / "datacenters.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0]))
        w.writeheader(); w.writerows(keep)
    print(len(rows), "in box ->", len(keep), "sites", Counter(r["cls"] for r in keep))


if __name__ == "__main__":
    main()
