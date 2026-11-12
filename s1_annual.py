"""Annual Sentinel-1 radar stack per site, on the same 128x128 px 10 m grid as track_data.py (one Earth Engine call per site).
  bridges/<site>/track/s1_annual.npz  x (11, 3, 128, 128) float16 per year 2016-2026: VV median dB, VH median dB, VV temporal sd dB
                                       (IW mode, both orbit directions; 0 = no scenes that year); years
Radar sees through cloud and responds to steel, formwork and new concrete edges, which optical 10 m pixels blur.
Usage: python3 s1_annual.py [site ...]   (all SITES by default; resumable; 2 threads: the project is in Earth Engine Restricted Mode)"""
import sys
from concurrent.futures import ThreadPoolExecutor
import ee, numpy as np
from fetch_dw import login
from fetch_naip import SITES, ROOT
from track_data import origin, pixels

YEARS = range(2016, 2027)


def stack(lon, lat):
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(ee.Geometry.Point(lon, lat))
           .filter(ee.Filter.eq("instrumentMode", "IW")).filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")).select(["VV", "VH"]))
    blank = ee.ImageCollection([ee.Image.constant([0, 0]).rename(["VV", "VH"]).toFloat().updateMask(0)])  # keeps empty years valid
    out = []
    for y in YEARS:
        c = col.filterDate(f"{y}-01-01", f"{y + 1}-01-01").merge(blank)
        med = c.median()
        out.append(ee.Image.cat([med.select("VV"), med.select("VH"), c.select("VV").reduce(ee.Reducer.stdDev())])
                   .unmask(0).toFloat().rename([f"{y}_vv", f"{y}_vh", f"{y}_sd"]))
    return ee.Image.cat(out)


def site(name):
    dest = ROOT / name / "track" / "s1_annual.npz"
    if dest.exists() or not dest.parent.exists():
        return
    lat, lon = SITES[name]
    x0, y0, crs = origin(lat, lon)
    a = pixels(stack(lon, lat), x0, y0, crs).reshape(len(YEARS), 3, 128, 128)
    np.savez_compressed(dest, x=a.astype("float16"), years=np.array(list(YEARS)))
    print(f"  {name}: done", flush=True)


def main():
    login()
    names = sys.argv[1:] or list(SITES)
    with ThreadPoolExecutor(2) as ex:
        for n, f in [(n, ex.submit(site, n)) for n in names]:
            try:
                f.result()
            except Exception as e:
                print(f"  {n} failed:", str(e)[:120], flush=True)


if __name__ == "__main__":
    main()
