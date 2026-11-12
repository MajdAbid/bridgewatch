"""Recent-change signal for "is work going on now?": no training, so it is not limited by how few labelled sites were active in 2025-26.
Per site, 400 m box, Sentinel-2 quarterly composites (bands B2 B3 B4 B8 B11 B12):
  recent = the last 6 quarters (2025Q2-2026Q3), before = the 8 quarters before them (2023Q2-2025Q1)
  z = |mean(recent) - mean(before)| / (spread of the same quarter across 2016-2024 + 0.01), RMS over bands, matched by quarter of year
  s2_recent = 80th percentile of z in the box (a work zone covers part of the box, not all of it)
  s1_recent = |VV 2026 - mean VV 2024-25| / sd of VV year-to-year 2016-2024, 80th percentile in the box (Sentinel-1, cloud-free)
Writes labels/recent.csv. Usage: python3 recent.py"""
import csv
import numpy as np
from fetch_naip import ROOT, SITES

C40, B = slice(44, 84), [1, 2, 3, 7, 11, 12]


def s2_recent(d):
    x = np.load(d / "s2_quarterly.npz")["x"][:, B, C40, C40].astype("float32") / 1e4  # (43, 6, 40, 40), 2016Q1..2026Q3
    x[x == 0] = np.nan
    rec, bef = range(37, 43), range(29, 37)
    with np.errstate(all="ignore"):
        sd = np.nanmean([np.nanstd(x[q:36:4], 0) for q in range(4)], 0)  # same-quarter spread over 2016-2024
        z = np.abs(np.nanmean(x[list(rec)], 0) - np.nanmean(x[list(bef)], 0)) / (sd + 0.01)
        return float(np.nanpercentile(np.sqrt(np.nanmean(z ** 2, 0)), 80))


def s1_recent(d):
    f = d / "s1_annual.npz"
    if not f.exists():
        return np.nan
    x = np.load(f)["x"][:, 0, C40, C40].astype("float32")  # VV dB per year 2016..2026
    x[x == 0] = np.nan
    with np.errstate(all="ignore"):
        sd = np.nanstd(np.diff(x[:9], axis=0), 0)
        z = np.abs(x[10] - np.nanmean(x[8:10], 0)) / (sd + 0.3)
        return float(np.nanpercentile(z, 80))


def main():
    with open(ROOT.parent / "labels" / "recent.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["site", "s2_recent", "s1_recent"])
        for s in SITES:
            d = ROOT / s / "track"
            if (d / "s2_quarterly.npz").exists():
                w.writerow([s, round(s2_recent(d), 3), round(s1_recent(d), 3)])


if __name__ == "__main__":
    main()
