"""Latest activity pictures for the dashboard: the most recent cloud-free Sentinel-2 scenes over each site's 1.28 km square.
Per site, newest first within the last DAYS days: true colour (L2A B4 B3 B2) masked with Cloud Score+; a scene counts when
>= 90 % of the square is clear and has data. Keeps N scenes, plus the clearest scene about one year before the newest.
Writes dashboard/proof/<site>/latest_<date>.jpg (256 px, 400 m box) and dashboard/proof/<site>/latest.json
  {"dates": [newest..], "year_before": date or null, "checked": iso time}
Usage: python3 fetch_latest.py [site ...]   (all sites in labels/site_scores.csv by default; re-run to refresh)"""
import csv, datetime as dt, json, sys
from concurrent.futures import ThreadPoolExecutor
import ee, numpy as np
from PIL import Image, ImageDraw
from fetch_dw import login
from fetch_naip import SITES, ROOT
from track_data import origin, pixels

N, DAYS, CLEAR = 6, 150, 0.9
PROOF = ROOT.parent / "dashboard" / "proof"
S2, CS = "COPERNICUS/S2_SR_HARMONIZED", "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"


def scenes(lon, lat, start, end):
    """(image id, date) newest first, one per day, only scenes that already have a Cloud Score+ image"""
    pt = ee.Geometry.Point(lon, lat)
    col = ee.ImageCollection(S2).filterBounds(pt).filterDate(start, end).sort("system:time_start", False)
    scored = set(ee.ImageCollection(CS).filterBounds(pt).filterDate(start, end).aggregate_array("system:index").getInfo())
    seen, out = set(), []
    for iid, t in col.reduceColumns(ee.Reducer.toList(2), ["system:index", "system:time_start"]).get("list").getInfo():
        day = dt.datetime.utcfromtimestamp(t / 1000).date().isoformat()
        if day not in seen and iid in scored:
            seen.add(day); out.append((iid, day))
    return out


def grab(iid, x0, y0, crs):
    """-> (uint8 RGB 128x128, clear fraction)"""
    img = ee.Image(f"{S2}/{iid}").select(["B4", "B3", "B2"]).addBands(ee.Image(f"{CS}/{iid}").select("cs_cdf"))
    a = pixels(img.toFloat().unmask(-99), x0, y0, crs)
    ok = (a[3] >= 0.6) & (a[0] > 0)
    rgb = (np.clip(a[:3].transpose(1, 2, 0) / 3000, 0, 1) ** 0.8 * 255).astype("uint8")
    return rgb, float(ok.mean())


def save(rgb, dest):
    im = Image.fromarray(rgb).resize((256, 256), Image.NEAREST)
    ImageDraw.Draw(im).rectangle([88, 88, 167, 167], outline=(255, 255, 255), width=1)
    im.save(dest, quality=85)


def site(name):
    lat, lon = SITES[name]
    x0, y0, crs = origin(lat, lon)
    out = PROOF / name
    out.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    kept = []
    for iid, day in scenes(lon, lat, (today - dt.timedelta(DAYS)).isoformat(), (today + dt.timedelta(1)).isoformat()):
        rgb, clear = grab(iid, x0, y0, crs)
        if clear >= CLEAR:
            save(rgb, out / f"latest_{day}.jpg"); kept.append(day)
            if len(kept) == N:
                break
    before = None
    if kept:  # clearest scene within +-30 days of one year before the newest
        ref = dt.date.fromisoformat(kept[0]) - dt.timedelta(365)
        best = (0, None, None)
        for iid, day in scenes(lon, lat, (ref - dt.timedelta(30)).isoformat(), (ref + dt.timedelta(31)).isoformat()):
            rgb, clear = grab(iid, x0, y0, crs)
            if clear > best[0]:
                best = (clear, day, rgb)
            if clear >= 0.98:
                break
        if best[1] and best[0] >= CLEAR:
            save(best[2], out / f"latest_{best[1]}.jpg"); before = best[1]
    for f in out.glob("latest_*.jpg"):  # drop pictures from an older run
        if f.stem[7:] not in kept + [before]:
            f.unlink()
    json.dump(dict(dates=kept, year_before=before, checked=dt.datetime.now().isoformat(timespec="minutes")), open(out / "latest.json", "w"))
    return name, len(kept)


def main():
    login()
    names = sys.argv[1:] or [r["site"] for r in csv.DictReader(open(ROOT.parent / "labels" / "site_scores.csv"))]
    with ThreadPoolExecutor(3) as ex:  # Earth Engine Restricted Mode: keep concurrency low
        for n, f in [(n, ex.submit(site, n)) for n in names]:
            try:
                print(" ", *f.result(), flush=True)
            except Exception as e:
                print(f"  {n} failed:", e, flush=True)


if __name__ == "__main__":
    main()
