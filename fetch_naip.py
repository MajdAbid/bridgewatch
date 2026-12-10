import json, urllib.request, pathlib, sys
from PIL import Image, ImageDraw

HOME = ("NY", "NJ", "CT", "PA")   # the four-state area reported separately
C40 = slice(44, 84)                # the 400 m box around the bridge, in the 128 x 128 px square

# name -> (lat, lon); geocoded via Nominatim
SITES = {
    "portal_north":      (40.75348, -74.09525),
    "newark_bay":        (40.69667, -74.12264),
    "basilone_raritan":  (40.48832, -74.39625),
    "i95_delaware":      (40.11743, -74.83181),
    "route50_capemay":   (39.29891, -74.76631),
    "route82_rahway":    (40.69488, -74.30697),
    "route208_fairlawn": (40.93584, -74.11751),
    # construction projects active 2016-2026 (for track.py)
    "goethals_bridge":   (40.63540, -74.19680),
    "bayonne_bridge":    (40.64130, -74.14240),
    "kosciuszko_bridge": (40.72860, -73.92760),
    "mario_cuomo_bridge": (41.07060, -73.87320),
    "lga_terminal_b":    (40.77400, -73.87200),
    "jfk_terminal_one":  (40.64310, -73.78910),
    "ewr_terminal_a":    (40.68800, -74.18100),
    "hudson_tunnel_tonnelle": (40.76950, -74.03720),
    "hudson_yards":      (40.75590, -74.00050),
    "willets_point":     (40.75850, -73.84200),
    "ubs_arena_belmont": (40.71170, -73.72590),
    "hunts_point":       (40.81260, -73.88400),
    "route72_manahawkin": (39.66270, -74.20520),
    "liberty_state_park": (40.70400, -74.05600),
    "direct_connection_bellmawr": (39.86760, -75.09460),
    "nj_wind_port":      (39.48560, -75.53840),
    "paulsboro_port":    (39.84900, -75.23300),
    "i95_cap_philly":    (39.94620, -75.13960),
    "mill_basin_bridge": (40.60470, -73.89900),
    "gowanus_canal":     (40.67290, -73.99740),
    "american_dream":    (40.80850, -74.07020),
    "port_newark":       (40.68730, -74.14990),
    "fresh_kills_park":  (40.57770, -74.18000),
}
import csv
for _f in ("bridges.csv", "datacenters.csv"):  # NBI bridges (bridges_nbi.py), data centers (dc_sites.py)
    _p = pathlib.Path(__file__).parent / "labels" / _f
    if _p.exists():
        SITES.update({r["site"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(_p))})
HALF_LON, HALF_LAT, PX = 0.0045, 0.0036, 800
ROOT = pathlib.Path(__file__).parent / "bridges"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
RAST = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"


def post(url, body):
    r = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))


def bbox(lat, lon):
    return f"{lon-HALF_LON:.5f},{lat-HALF_LAT:.5f},{lon+HALF_LON:.5f},{lat+HALF_LAT:.5f}"


def naip_item(lat, lon, year):
    d = post(STAC, {"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                    "datetime": f"{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z", "limit": 1})
    f = d["features"][0]
    return f["id"], f["properties"]["datetime"][:10]


def s2_item(lat, lon, year):
    d = post(STAC, {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [lon, lat]},
                    "datetime": f"{year}-06-01T00:00:00Z/{year}-09-30T23:59:59Z",
                    "query": {"eo:cloud_cover": {"lt": 40}}, "limit": 30})
    f = min(d["features"], key=lambda x: x["properties"]["eo:cloud_cover"])
    return f["id"], f["properties"]["datetime"][:10], f["properties"]["eo:cloud_cover"]


def png(kind, item, lat, lon, dest):
    url = f"{RAST}/{bbox(lat, lon)}/{PX}x{PX}.png?collection={kind}&item={item}"
    if kind == "naip":
        url += "&assets=image&asset_bidx=image%7C1,2,3"
    else:
        url += "&assets=visual"
    urllib.request.urlretrieve(url, dest)


def day_dir(site, day, source):
    p = ROOT / site / source / day  # bridges/<site>/<source>/<day>
    p.mkdir(parents=True, exist_ok=True)
    return p


def collect(name, lat, lon):
    shots = []
    for y in range(2010, 2024):
        try:
            iid, date = naip_item(lat, lon, y)
        except IndexError:
            continue
        dest = day_dir(name, date, "naip") / "rgb.png"
        png("naip", iid, lat, lon, dest)
        shots.append((y, dest))
        print(f"  naip {name:18} {y}  {date}")
    montage(shots, ROOT / name / "naip" / "montage.png")
    shots = []
    for y in range(2015, 2025):
        try:
            iid, date, cc = s2_item(lat, lon, y)
        except (ValueError, KeyError):
            continue
        dest = day_dir(name, date, "s2_visual") / "rgb.png"
        png("sentinel-2-l2a", iid, lat, lon, dest)
        shots.append((y, dest))
        print(f"  s2   {name:18} {y}  {date}  cloud {cc:.0f}%")
    montage(shots, ROOT / name / "s2_visual" / "montage.png")


def montage(shots, dest):
    tile, cols, pad, hdr = 320, 4, 6, 22
    rows = (len(shots) + cols - 1) // cols
    m = Image.new("RGB", (cols * (tile + pad) + pad, rows * (tile + pad + hdr) + pad), "white")
    draw = ImageDraw.Draw(m)
    for i, (y, path) in enumerate(shots):
        r, c = divmod(i, cols)
        x, y0 = pad + c * (tile + pad), pad + r * (tile + pad + hdr)
        draw.text((x + 4, y0 + 5), str(y), fill="black")
        m.paste(Image.open(path).convert("RGB").resize((tile, tile)), (x, y0 + hdr))
    m.save(dest)
    print("  montage ->", dest)


def main():
    only = sys.argv[1:] or None
    for name, (lat, lon) in SITES.items():
        if only and name not in only:
            continue
        print(f"== {name} ==")
        collect(name, lat, lon)


if __name__ == "__main__":
    main()