"""Bridge sites from the FHWA National Bridge Inventory -> labels/bridges.csv (also loaded into fetch_naip.SITES).
Bridges >= 150 m long (several 10 m pixels). Class from NBI:
  new            year built 2018-2025 (construction overlaps 2016-2026)
  reconstructed  year reconstructed 2018-2025, built earlier
  stable         built <= 2000, not reconstructed after 2005 (control / false-flag candidates)
One site per 1.28 km square (positives win), none on top of the original 30 sites.
Home states (NY NJ CT PA): every positive + n_stable stable. Other states: n_pos_us longest positives + n_stable_us stable.
Usage: python3 bridges_nbi.py <nbi_dir> [n_stable] [n_pos_us] [n_stable_us]   (nbi_dir holds e.g. NJ25.txt, from fhwa.dot.gov/bridge/nbi)
       python3 bridges_nbi.py <nbi_dir> --add <home_stable> <us_new> <us_recon> <us_stable>
         keeps every site already in bridges.csv and appends up to that many more per class (home new/reconstructed: all left)"""
import csv, math, random, sys
from collections import Counter
from pathlib import Path

OUT = Path(__file__).parent / "labels" / "bridges.csv"
MIN_LEN, SEP_KM = 150, 1.0
HOME = ("NY", "NJ", "CT", "PA")


def dms(s, w):  # NBI DDMMSSss / DDDMMSSss -> degrees
    s = s.strip().zfill(w)
    return None if not s.strip("0") else int(s[:w - 6]) + int(s[w - 6:w - 4]) / 60 + int(s[w - 4:]) / 360000


def km(a, b):
    return math.hypot((a[0] - b[0]) * 111, (a[1] - b[1]) * 111 * math.cos(math.radians(a[0])))


def main():
    src, add = Path(sys.argv[1]), sys.argv[2:3] == ["--add"]
    if add:
        hs, un, ur, us = [int(a) for a in sys.argv[3:7]]
        cap = {(True, "new"): 10**9, (True, "reconstructed"): 10**9, (True, "stable"): hs, (False, "new"): un, (False, "reconstructed"): ur, (False, "stable"): us}
    else:
        n_stable, n_pos_us, n_stable_us = [int(a) for a in sys.argv[2:5]] + [150, 0, 0][len(sys.argv[2:5]):]
        cap = {(True, "new"): 10**9, (True, "reconstructed"): 10**9, (True, "stable"): n_stable, (False, "new"): n_pos_us, (False, "reconstructed"): n_pos_us, (False, "stable"): n_stable_us}
    states = [f.name[:2] for f in sorted(src.glob("??25.txt"))] if add or cap[(False, "new")] or cap[(False, "stable")] else list(HOME)
    from fetch_naip import SITES  # original 30 (+ bridges.csv, which only matters with --add)
    old = list(csv.DictReader(open(OUT))) if add else []
    taken = [v for k, v in SITES.items() if not k.startswith(("nbi_", "dc_"))] + [(float(r["lat"]), float(r["lon"])) for r in old]
    have = {r["site"] for r in old}
    pos, stable = [], []
    for st in states:
        for r in csv.DictReader(open(src / f"{st}25.txt", encoding="latin-1"), quotechar="'"):
            try:
                L, yb, yr = float(r["STRUCTURE_LEN_MT_049"] or 0), int(r["YEAR_BUILT_027"] or 0), int(r["YEAR_RECONSTRUCTED_106"] or 0)
            except ValueError:
                continue
            lat, lon = dms(r["LAT_016"], 8), dms(r["LONG_017"], 9)
            if L < MIN_LEN or not lat or not lon:
                continue
            cls = "new" if 2018 <= yb <= 2025 else "reconstructed" if 2018 <= yr <= 2025 else "stable" if yb <= 2000 and yr <= 2005 else None
            if not cls:
                continue
            row = dict(site=f"nbi_{st}_{r['STRUCTURE_NUMBER_008'].strip().replace(' ', '')}", state=st, cls=cls, lat=round(lat, 5), lon=round(-lon, 5),
                       length_m=L, year_built=yb, year_reconstructed=yr, carries=r["FACILITY_CARRIED_007"].strip(" '"),
                       crosses=r["FEATURES_DESC_006A"].strip(" '"), location=r["LOCATION_009"].strip(" '"), adt=r["ADT_029"].strip())
            if row["site"] not in have:
                (stable if cls == "stable" else pos).append(row)
    random.seed(0)
    random.shuffle(stable)
    home = lambda r: r["state"] in HOME
    used, keep = Counter(), []
    pos.sort(key=lambda r: -r["length_m"])  # longest (most visible) positives first, stable in random order
    for r in [r for r in pos if home(r)] + [r for r in stable if home(r)] + [r for r in pos if not home(r)] + [r for r in stable if not home(r)]:
        k, p = (home(r), r["cls"]), (r["lat"], r["lon"])
        if used[k] >= cap[k] or any(km(p, t) < SEP_KM for t in taken):
            continue
        keep.append(r)
        taken.append(p)
        used[k] += 1
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0]))
        w.writeheader()
        w.writerows(old + keep)
    print(len(old), "kept +", len(keep), "new sites", Counter((("home" if home(r) else "us"), r["cls"]) for r in keep), "->", OUT)


if __name__ == "__main__":
    main()
