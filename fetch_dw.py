import json, os, pathlib, sys, urllib.request
import ee
from fetch_naip import SITES, ROOT, HALF_LON, HALF_LAT, PX, montage, day_dir

PALETTE = ["419BDF", "397D49", "88B053", "7A87C6", "E49635", "DFC35A", "C4281B", "A59B8F", "B39FE1"]


def login():  # your own Google Cloud project with the Earth Engine API enabled
    project = os.environ["EE_PROJECT"]
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)


def dw_png(lat, lon, year, dest):
    region = ee.Geometry.Rectangle([lon - HALF_LON, lat - HALF_LAT, lon + HALF_LON, lat + HALF_LAT])
    img = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(region)
           .filterDate(f"{year}-06-01", f"{year}-10-01").select("label").mode())
    url = img.getThumbURL({"region": region, "dimensions": f"{PX}x{PX}", "format": "png",
                           "min": 0, "max": 8, "palette": PALETTE})
    urllib.request.urlretrieve(url, dest)


def main():
    login()
    only = sys.argv[1:] or list(SITES)
    for name in only:
        lat, lon = SITES[name]
        shots = []
        for y in range(2016, 2025):  # DW starts mid-2015, so 2016 is the first full summer
            dest = day_dir(name, f"{y}-06-01_{y}-09-30", "dw") / "label.png"  # composite, so a date range
            try:
                dw_png(lat, lon, y, dest)
            except Exception as e:
                print(f"  dw {name} {y} skipped: {e}")
                continue
            shots.append((y, dest))
            print(f"  dw {name:18} {y}")
        montage(shots, ROOT / name / "dw" / "montage.png")


if __name__ == "__main__":
    main()
