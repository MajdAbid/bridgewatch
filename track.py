"""Lasting-change tracking per site (needs track_data.py outputs and the OSCD-trained model from track_model.py).
A pixel has a *lasting* change at quarter k when every quarter in the year before k differs from every quarter in
the year after k (deep Siamese change probability), while quarters inside each year agree with each other:
  score_k = mean P(before, after) - mean P(within before, within after)
The same step test runs on AlphaEarth annual embeddings (1 - cosine) as an independent check.
Outputs in bridges/<site>/track/: track.json, onset.png, timeline.png, naip.png;  bridges/track_summary.{json,png}
Usage: <venv>/bin/python track.py [site ...]"""
import json, sys
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage
from fetch_naip import SITES, ROOT
from track_data import origin, to_wgs, N, RES
from track_model import load_model

W, W_AE = 4, 2           # quarters / years on each side of a candidate onset
TAU, TAU_AE = 0.35, 0.15  # minimum step score (deep prob units / cosine distance; stable sites have AE p99 ~0.05)
MIN_PX = 5               # smallest region kept: 5 px = 500 m2
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def step(P, w):
    """P (T,T,H,W) pairwise change for |i-j| <= 2w (nan elsewhere) -> score, cross (T,H,W), nan where k has < w/2 per side."""
    T = P.shape[0]
    score, cross = np.full((2, T) + P.shape[2:], np.nan, "float32")
    for k in range(1, T):
        b, a = list(range(max(0, k - w), k)), list(range(k, min(T, k + w)))
        if len(b) < max(2, w // 2) or len(a) < max(2, w // 2):
            continue
        c = np.nanmean([P[j, i] for j in b for i in a], 0)
        inner = [P[j, i] for g in (b, a) for j in g for i in g if j < i]
        cross[k], score[k] = c, c - np.nanmean(inner, 0)
    return score, cross


def deep_pairs(model, x, w):
    T = len(x)
    P = np.full((T, T, N, N), np.nan, "float32")
    xs = torch.from_numpy(x.astype("float32") / 10000).to(DEV)
    pairs = [(j, i) for j in range(T) for i in range(j + 1, min(T, j + 2 * w + 1))]
    with torch.no_grad():
        for s in range(0, len(pairs), 32):
            jj, ii = zip(*pairs[s:s + 32])
            p = torch.sigmoid(model(xs[list(jj)], xs[list(ii)]))[:, 0].cpu().numpy()
            for (j, i), pi in zip(pairs[s:s + 32], p):
                P[j, i] = pi
    return P


def ae_pairs(e, w):
    Y = len(e)
    P = np.full((Y, Y, N, N), np.nan, "float32")
    for j in range(Y):
        for i in range(j + 1, min(Y, j + 2 * w + 1)):
            P[j, i] = 1 - (e[j] * e[i]).sum(0)
    return P


def rgb(x):  # one quarter (13,H,W) L1C -> uint8 true colour
    return (np.clip(x[[3, 2, 1]].transpose(1, 2, 0) / 2500, 0, 1) ** 0.7 * 255).astype("uint8")


def track(name, model):
    d = ROOT / name / "track"
    s2 = np.load(d / "s2_quarterly.npz")
    ok = [(v == 0).all(0).mean() < 0.05 for v in s2["x"]]  # drop quarters with no cloud-free coverage
    x, quarters = s2["x"][ok], [str(q) for q in s2["quarters"][ok]]
    ae = np.load(d / "ae_annual.npz")
    e, years = ae["x"].astype("float32"), [int(y) for y in ae["years"]]

    score, cross = step(deep_pairs(model, x, W), W)
    best = np.nan_to_num(score, nan=-1).argmax(0)
    s_best = np.take_along_axis(np.nan_to_num(score, nan=-1), best[None], 0)[0]
    c_best = np.take_along_axis(np.nan_to_num(cross), best[None], 0)[0]
    lasting = (s_best > TAU) & (c_best > model.thr)
    ndwi = (x[:, 2] - x[:, 7]) / np.maximum(x[:, 2] + x[:, 7], 1).astype("float32")  # (B3-B8)/(B3+B8)
    wet = lambda sl: np.median(ndwi[sl], 0) > 0.2
    stays_water = np.stack([wet(slice(max(0, k - W), k)) & wet(slice(k, k + W)) if k else np.zeros((N, N), bool) for k in range(len(x))])
    lasting &= ~np.take_along_axis(stays_water, best[None], 0)[0]  # ships, turbidity, waves: water before and after is no change
    sa, _ = step(ae_pairs(e, W_AE), W_AE)
    best_ae = np.nan_to_num(sa, nan=-1).argmax(0)
    ae_change = np.nan_to_num(sa, nan=-1).max(0) > TAU_AE

    lab, n = ndimage.label(lasting)
    x0, y0, crs = origin(*SITES[name])
    wgs = to_wgs(SITES[name][1])
    regions = []
    for r in range(1, n + 1):
        m = lab == r
        if m.sum() < MIN_PX:
            lasting[m] = False
            continue
        ys, xs = np.where(m)
        k = int(np.bincount(best[m]).argmax())
        (lo0, la0), (lo1, la1) = wgs.transform(x0 + xs.min() * RES, y0 - ys.max() * RES - RES), wgs.transform(x0 + xs.max() * RES + RES, y0 - ys.min() * RES)
        regions.append(dict(onset=quarters[k], area_m2=int(m.sum() * RES * RES), score=round(float(s_best[m].mean()), 3),
                            bbox_px=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                            bbox_lonlat=[round(v, 6) for v in (lo0, la0, lo1, la1)],
                            ae_confirmed=round(float(ae_change[m].mean()), 2),
                            ae_onset_year=int(years[np.bincount(best_ae[m]).argmax()])))
    regions.sort(key=lambda r: -r["area_m2"])
    area_q = [int(((np.nan_to_num(score[k], nan=-1) > TAU) & (np.nan_to_num(cross[k]) > model.thr) & ~stays_water[k]).sum() * RES * RES) for k in range(len(quarters))]
    area_y = [int((np.nan_to_num(sa[k], nan=-1) > TAU_AE).sum() * RES * RES) for k in range(len(years))]
    doc = dict(site=name, latlon=SITES[name], grid=dict(crs=f"EPSG:{crs}", x0=x0, y0=y0, res_m=RES, size_px=N),
               params=dict(window_quarters=W, tau=TAU, window_years_ae=W_AE, tau_ae=TAU_AE, min_region_px=MIN_PX),
               quarters_used=quarters, years_ae=years, lasting_area_m2=int(lasting.sum() * RES * RES),
               ae_change_area_m2=int(ae_change.sum() * RES * RES),
               agreement_iou=round(float((lasting & ae_change).sum() / max(1, (lasting | ae_change).sum())), 3),
               new_lasting_change_m2_by_quarter=dict(zip(quarters, area_q)), ae_change_m2_by_year=dict(zip(map(str, years), area_y)),
               regions=regions)
    json.dump(doc, open(d / "track.json", "w"), indent=1)
    np.savez_compressed(d / "track_maps.npz", lasting=lasting, onset_index=best.astype("int16"), score=s_best, ae_change=ae_change, ae_onset_index=best_ae.astype("int16"))
    draw(name, d, x, quarters, years, lasting, best, ae_change, best_ae, area_q, area_y, regions)
    return doc


def draw(name, d, x, quarters, years, lasting, best, ae_change, best_ae, area_q, area_y, regions):
    cmap = plt.get_cmap("viridis")
    yr = np.array([int(q[:4]) + (int(q[-1]) - 1) / 4 for q in quarters])
    t0, t1 = yr.min(), yr.max()
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.6), dpi=110)
    k = quarters.index(regions[0]["onset"]) if regions else len(quarters) // 2
    for a, img, title in ((ax[0], rgb(x[max(0, k - W)]), f"before  {quarters[max(0, k - W)]}"),
                          (ax[1], rgb(x[min(len(x) - 1, k + W - 1)]), f"after  {quarters[min(len(x) - 1, k + W - 1)]}")):
        a.imshow(img); a.set_title(title, fontsize=9, loc="left")
    for a, mask, when, title in ((ax[2], lasting, yr[best], "lasting change (Siamese CNN), onset"),
                                 (ax[3], ae_change, np.array(years)[best_ae].astype(float), "lasting change (AlphaEarth embeddings), onset")):
        img = (rgb(x[-1]) * 0.45).astype("uint8")
        col = (cmap((when - t0) / max(t1 - t0, 1))[..., :3] * 255).astype("uint8")
        img[mask] = col[mask]
        a.imshow(img); a.set_title(title, fontsize=9, loc="left")
    for r in regions[:5]:
        x0_, y0_, x1_, y1_ = r["bbox_px"]
        for a in ax[:3]:
            a.add_patch(plt.Rectangle((x0_ - .5, y0_ - .5), x1_ - x0_, y1_ - y0_, fill=False, ec="#ffd400", lw=1))
        ax[2].text(x0_, y0_ - 1.5, r["onset"], color="#ffd400", fontsize=7)
    for a in ax: a.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(t0, t1))
    fig.colorbar(sm, ax=ax[2:], fraction=0.025, label="onset year")
    fig.suptitle(f"{name}: changes that last at least a year  (1.28 km square, 10 m pixels; yellow = 5 largest regions)", fontsize=10, x=0.01, ha="left")
    fig.savefig(d / "onset.png"); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(10, 5), dpi=110, sharex=True)
    ax[0].bar(yr, np.array(area_q) / 1e4, width=0.2, color="#2a6fdb")
    ax[0].set_ylabel("ha"); ax[0].set_title("New lasting change per quarter (Siamese CNN step test)", fontsize=9, loc="left")
    ax[1].bar(np.array(years) + 0.5, np.array(area_y) / 1e4, width=0.8, color="#1baa7c")
    ax[1].set_ylabel("ha"); ax[1].set_title("New lasting change per year (AlphaEarth embedding step test)", fontsize=9, loc="left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e3e6ea")
    fig.suptitle(name, fontsize=10, x=0.01, ha="left"); fig.tight_layout(); fig.savefig(d / "timeline.png"); plt.close(fig)

    naips = sorted(d.glob("naip_*.png"))
    if len(naips) >= 2:
        fig, ax = plt.subplots(1, 2, figsize=(12, 6.2), dpi=110)
        for a, p in zip(ax, (naips[0], naips[-1])):
            a.imshow(Image.open(p).convert("RGB"))
            a.contour(np.kron(lasting, np.ones((8, 8))), levels=[0.5], colors="#ffd400", linewidths=0.8)
            a.set_title(f"NAIP {p.stem[5:]}", fontsize=9, loc="left"); a.axis("off")
        fig.suptitle(f"{name}: NAIP before/after with lasting Sentinel-2 change outlined (yellow)", fontsize=10, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(d / "naip.png"); plt.close(fig)


def main():
    model = load_model().to(DEV).eval()
    names = sys.argv[1:] or [n for n in SITES if (ROOT / n / "track" / "ae_annual.npz").exists()]
    docs = []
    for n in names:
        doc = track(n, model)
        docs.append({k: doc[k] for k in ("site", "lasting_area_m2", "ae_change_area_m2", "agreement_iou")} | {"n_regions": len(doc["regions"]), "top": doc["regions"][:3]})
        print(f"  {n:28} lasting {doc['lasting_area_m2'] / 1e4:6.2f} ha  ae {doc['ae_change_area_m2'] / 1e4:6.2f} ha  iou {doc['agreement_iou']:.2f}  regions {len(doc['regions'])}", flush=True)
    if len(names) > 1:
        json.dump(docs, open(ROOT / "track_summary.json", "w"), indent=1)
        cols = 6
        rows = -(-len(names) // cols)
        fig, ax = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2), dpi=100)
        for a in ax.flat: a.axis("off")
        for a, n in zip(ax.flat, names):
            m = np.load(ROOT / n / "track" / "track_maps.npz")
            x = np.load(ROOT / n / "track" / "s2_quarterly.npz")["x"][-2]
            img = (rgb(x) * 0.5).astype("uint8"); img[m["lasting"]] = (255, 212, 0)
            a.imshow(img); a.set_title(n, fontsize=8)
        fig.suptitle("Lasting change (yellow) over the latest Sentinel-2 quarter", fontsize=11, x=0.01, ha="left")
        fig.tight_layout(); fig.savefig(ROOT / "track_summary.png"); plt.close(fig)


if __name__ == "__main__":
    main()
