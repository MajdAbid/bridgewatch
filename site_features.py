"""Per-site feature sequences for the site-level classifier (site_model.py), from track_data.py / track.py outputs.
  s2   (11, 768)  per year 2016-2026: annual median of the quarterly composites, central 64x64 px (640 m) crop,
                  through the OSCD-trained Siamese encoder (track_model.py), global-average-pooled layer3 + layer4
  ae   (9, 64)    per year 2017-2025: AlphaEarth embedding averaged over the central 40x40 px (400 m)
  trk  (6,)       tracker summary: log1p lasting ha in 400 m box and whole square, embedding-change share, score p90/p99, water share
  s2q  (43, 768)  per quarter 2016Q1-2026Q3: the same encoder on the quarterly composite (gaps filled from the pixel's
                  all-quarter median), with s2q_ok = quarter has >= 50 % clear data; written to bridges/site_seq.npz (same rows)
Writes bridges/site_feats.npz: one row per NBI site in labels/bridge_labels.csv, plus the 30 original projects (label -1, never trained on),
plus the data centers in labels/datacenters.csv (nbi_cls "datacenter", label from Dynamic World: new 1, stable 0, mixed -1).
Usage: <venv>/bin/python site_features.py"""
import csv
import numpy as np, torch
from fetch_naip import ROOT, SITES
from track_data import YEARS_S2
from track_model import load_model

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
C64, C40 = slice(32, 96), slice(44, 84)


def annual(x):
    """(43, 13, 128, 128) int16 quarterly, 0 = no data -> (11, 13, 64, 64) float32 annual medians, gaps filled from nearest year."""
    x = x[:, :, C64, C64].astype("float32")
    x[x == 0] = np.nan
    y = np.stack([np.nanmedian(x[4 * i:4 * i + 4], 0) for i in range(len(YEARS_S2))])  # 2026 has 3 quarters
    ok = [np.isfinite(v).mean() > 0.5 for v in y]
    if not any(ok):
        return None
    for i in range(len(y)):  # whole-year gaps: nearest good year
        if not ok[i]:
            y[i] = y[min((j for j in range(len(y)) if ok[j]), key=lambda j: abs(j - i))]
    return np.nan_to_num(y, nan=np.nanmedian(y)) / 10000


def quarterly(x):
    """(43, 13, 128, 128) int16 -> (43, 13, 64, 64) float32 composites with gaps from the per-pixel median, (43,) bool >= 50 % clear"""
    x = x[:, :, C64, C64].astype("float32")
    x[x == 0] = np.nan
    ok = np.isfinite(x).mean((1, 2, 3)) >= 0.5
    with np.errstate(all="ignore"):
        med = np.nanmedian(x, 0)
    x = np.where(np.isfinite(x), x, med[None])
    return np.nan_to_num(x, nan=np.nanmedian(x)) / 10000, ok


def pooled(enc, x):
    with torch.no_grad():
        f = enc(torch.from_numpy(x).to(DEV))
        return torch.cat([f[-2].mean((2, 3)), f[-1].mean((2, 3))], 1).cpu().numpy()


def main():
    enc = load_model().enc.to(DEV).eval()
    rows, S2, AE, TRK, S2Q, QOK = [], [], [], [], [], []
    nbi = list(csv.DictReader(open(ROOT.parent / "labels" / "bridge_labels.csv")))
    flagship = [dict(site=n, state="", lat=lat, lon=lon, length_m="0", nbi_cls="project", label="-1", label_source="flagship_30")
                for n, (lat, lon) in SITES.items() if not n.startswith(("nbi_", "dc_"))]  # the 30 projects: scored, never trained on
    dc = [dict(site=r["site"], state=r["state"], lat=r["lat"], lon=r["lon"], length_m="0", nbi_cls="datacenter",
               label={"new": "1", "stable": "0", "mixed": "-1"}[r["cls"]], label_source="dw")
          for r in csv.DictReader(open(ROOT.parent / "labels" / "datacenters.csv"))]
    for r in nbi + flagship + dc:
        d = ROOT / r["site"] / "track"
        if not (d / "track_maps.npz").exists():
            continue
        xq = np.load(d / "s2_quarterly.npz")["x"]
        y = annual(xq)
        if y is None:
            continue
        S2.append(pooled(enc, y))
        q, ok = quarterly(xq)
        S2Q.append(pooled(enc, q).astype("float16")); QOK.append(ok)
        ae = np.load(d / "ae_annual.npz")
        e = ae["x"][:, :, C40, C40].astype("float32").mean((2, 3))
        AE.append(e if len(e) == 9 else np.resize(e, (9, 64)))  # ponytail: assumes all 9 AE years exist (true for CONUS)
        m = np.load(d / "track_maps.npz")
        x = np.load(d / "s2_quarterly.npz")["x"][:, :, C40, C40].astype("float32")
        nd = np.median((x[:, 2] - x[:, 7]) / np.maximum(x[:, 2] + x[:, 7], 1), 0)
        sc = m["score"][C40, C40]
        TRK.append([np.log1p(m["lasting"][C40, C40].sum() / 100), np.log1p(m["lasting"].sum() / 100), m["ae_change"][C40, C40].mean(),
                    np.percentile(sc, 90), np.percentile(sc, 99), (nd > 0.2).mean()])
        rows.append(r)
    keys = ["site", "state", "lat", "lon", "length_m", "nbi_cls", "label", "label_source"]
    np.savez_compressed(ROOT / "site_feats.npz", s2=np.stack(S2).astype("float32"), ae=np.stack(AE), trk=np.array(TRK, "float32"),
                        **{k: np.array([r[k] for r in rows]) for k in keys})
    np.savez_compressed(ROOT / "site_seq.npz", s2q=np.stack(S2Q), s2q_ok=np.stack(QOK), site=np.array([r["site"] for r in rows]))
    print(len(rows), "sites")


if __name__ == "__main__":
    main()
