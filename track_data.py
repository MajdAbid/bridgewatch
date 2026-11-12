"""Inputs for change tracking, one 1.28 km square per site on a 10 m UTM grid (128x128 px): UTM 18N east of 84 W
(the tristate grid, <1 % scale error there), the site's own UTM zone further west.
  bridges/<site>/track/s2_quarterly.npz  x (T,13,128,128) int16 L1C TOA*1e4, Cloud Score+ masked quarterly median (0 = no data); quarters
  bridges/<site>/track/ae_annual.npz     x (Y,64,128,128) float16 AlphaEarth embeddings; years
  bridges/<site>/track/naip_<date>.png   earliest (>=2015) and latest NAIP over the same square
Usage: python3 track_data.py [site ...]   (resumable per file)"""
import sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import ee, numpy as np, pyproj
from fetch_dw import login
from fetch_naip import SITES, ROOT, RAST, naip_item

N, RES = 128, 10
S2B = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12"]  # OSCD band order
YEARS_S2, YEARS_AE = range(2016, 2027), range(2017, 2026)


def epsg(lon):  # UTM 18N kept for every site east of 84 W, so existing tristate data stays valid
    return 32618 if lon > -84 else 32600 + int((lon + 180) // 6) + 1


def to_wgs(lon):
    return pyproj.Transformer.from_crs(epsg(lon), 4326, always_xy=True)


def origin(lat, lon):  # top-left corner, snapped to the 10 m grid -> x0, y0, epsg
    x, y = pyproj.Transformer.from_crs(4326, epsg(lon), always_xy=True).transform(lon, lat)
    return round(x / RES) * RES - N * RES // 2, round(y / RES) * RES + N * RES // 2, epsg(lon)


def pixels(img, x0, y0, crs=32618, n=N, res=RES):
    grid = {"dimensions": {"width": n, "height": n}, "crsCode": f"EPSG:{crs}",
            "affineTransform": {"scaleX": res, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -res, "translateY": y0}}
    for wait in (5, 20, 60, 0):  # EE throttles under load
        try:
            a = ee.data.computePixels({"expression": img, "fileFormat": "NUMPY_NDARRAY", "grid": grid})
            return np.stack([a[n] for n in a.dtype.names])
        except ee.EEException:
            if not wait:
                raise
            time.sleep(wait)


def s2_year(lon, lat, year):
    pt = ee.Geometry.Point(lon, lat)
    col = (ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterBounds(pt)
           .linkCollection(ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"), ["cs_cdf"])
           .map(lambda i: i.updateMask(i.select("cs_cdf").gte(0.6)).select(S2B)))
    blank = ee.ImageCollection([ee.Image.constant([0] * len(S2B)).rename(S2B).updateMask(0)])  # keeps empty quarters valid
    qs = []
    for q in range(4):
        start = ee.Date.fromYMD(year, 3 * q + 1, 1)
        qs.append(col.filterDate(start, start.advance(3, "month")).merge(blank).median()
                  .unmask(0).toInt16().rename([f"Q{q + 1}_{b}" for b in S2B]))
    return ee.Image.cat(qs)


def site(name):
    lat, lon = SITES[name]
    x0, y0, crs = origin(lat, lon)
    out = ROOT / name / "track"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "s2_quarterly.npz").exists():
        x = np.concatenate([pixels(s2_year(lon, lat, y), x0, y0, crs).reshape(4, len(S2B), N, N) for y in YEARS_S2])
        quarters = [f"{y}Q{q}" for y in YEARS_S2 for q in range(1, 5)]
        keep = [i for i, q in enumerate(quarters) if q <= "2026Q3"]  # 2026Q4 not over yet
        np.savez_compressed(out / "s2_quarterly.npz", x=x[keep], quarters=np.array(quarters)[keep])
    if not (out / "ae_annual.npz").exists():
        col, xs, years = ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL").filterBounds(ee.Geometry.Point(lon, lat)), [], []
        for y in YEARS_AE:
            sub = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01")
            if sub.size().getInfo():
                xs.append(pixels(sub.mosaic(), x0, y0, crs).astype("float16")); years.append(y)
        np.savez_compressed(out / "ae_annual.npz", x=np.stack(xs), years=np.array(years))
    (lo0, la1), (lo1, la0) = to_wgs(lon).transform(x0, y0), to_wgs(lon).transform(x0 + N * RES, y0 - N * RES)
    found = []
    for y in range(2015, 2026):
        try:
            found.append(naip_item(lat, lon, y))
        except IndexError:
            pass
    for iid, date in {found[0], found[-1]} if found else ():
        dest = out / f"naip_{date}.png"
        if not dest.exists():
            urllib.request.urlretrieve(f"{RAST}/{lo0:.6f},{la0:.6f},{lo1:.6f},{la1:.6f}/1024x1024.png"
                                       f"?collection=naip&item={iid}&assets=image&asset_bidx=image%7C1,2,3", dest)
    print(f"  {name}: done", flush=True)


def main():
    login()
    names = sys.argv[1:] or list(SITES)
    with ThreadPoolExecutor(6) as ex:
        for n, f in [(n, ex.submit(site, n)) for n in names]:
            try:
                f.result()
            except Exception as e:
                print(f"  {n} failed:", e, flush=True)


if __name__ == "__main__":
    main()
