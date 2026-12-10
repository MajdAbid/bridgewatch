"""Time-lapse GIF of one site, 2016-2026: the Sentinel-2 image of each quarter with lasting change painted in once it
has started, over the public record and the area the satellite saw change.
Needs bridges/<site>/track/{s2_quarterly,track_maps}.npz (track_data.py, track.py).
Usage: python3 animate.py [--out DIR] site [site ...]   -> DIR/<site>.gif (default: dashboard/proof/<site>/timelapse.gif)"""
import csv, json, sys, textwrap
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from fetch_naip import ROOT

L = ROOT.parent / "labels"
BLUE, GREY, ORANGE, INK, SOFT, GRID, PAPER = "#2a78d6", "#c3c2b7", "#eb6834", "#1d1c1a", "#6f6d66", "#e4e1d8", "#faf8f3"
plt.rcParams.update({"font.family": ["Charter", "Georgia", "DejaVu Serif"], "font.size": 9, "text.color": INK,
                     "axes.edgecolor": GRID, "xtick.color": SOFT, "ytick.color": SOFT})
E = json.load(open(L / "eval.json"))["sites"]
B = {r["site"]: r for r in csv.DictReader(open(L / "bridge_labels.csv"))}


def record(site, Q):
    """quarter states (0 none, 1 building, 2 finished), milestone quarters and a name. The 30 reference projects carry
    hand-made quarterly labels (labels/eval.json); other bridges use the web-checked start and end year."""
    if site in E:
        v = E[site]
        return v["label"], [m["q"] for m in v["milestones"]], v["project"].split(" (")[0].split(":")[0].split(",")[0]
    r = B[site]; a, b = r["start"][:4], r["end"][:4]
    a, b = (int(a) if a.isdigit() else None), (int(b) if b.isdigit() else None)
    lab = [0 if a is None or int(q[:4]) < a else 1 if b is None or int(q[:4]) <= b else 2 for q in Q]
    return lab, [], r["name"].split(",")[0]


def rgb(x):  # (13,H,W) L1C TOA*1e4 -> (H,W,3) in 0..1; None when more than a fifth of the square has no clear data
    v = x[[3, 2, 1]].astype("float32").transpose(1, 2, 0)
    return None if (v == 0).all(-1).mean() > 0.2 else np.clip((v / 2500) ** 0.8, 0, 1)


def run(site, dest):
    d = ROOT / site / "track"; S, M = np.load(d / "s2_quarterly.npz"), np.load(d / "track_maps.npz")
    Q, X = list(S["quarters"]), S["x"]; n = len(Q)
    lab, miles, name = record(site, Q)
    on = np.where(M["lasting"], M["onset_index"], 999)          # quarter each lasting-change pixel started
    ha = np.array([(on <= t).sum() * 0.01 for t in range(n)])   # 10 m pixel = 0.01 ha, cumulative
    paint = plt.get_cmap("viridis")(np.clip(on / (n - 1), 0, 1)); paint[..., 3] = 0.6

    fig = plt.figure(figsize=(5, 6.3), facecolor=PAPER)
    g = fig.add_gridspec(3, 1, height_ratios=[5, 0.35, 1.3], hspace=0.08, left=0.15, right=0.95, top=0.9, bottom=0.06)
    fig.text(0.05, 0.955, textwrap.shorten(name, 34, placeholder="…"), fontsize=15, va="center")
    when = fig.text(0.95, 0.955, "", fontsize=15, va="center", ha="right", color=SOFT)

    ax = fig.add_subplot(g[0]); ax.set_axis_off()
    im = ax.imshow(np.zeros((128, 128, 3)), interpolation="nearest")
    ov = ax.imshow(np.zeros((128, 128, 4)), interpolation="nearest")
    ax.add_patch(plt.Rectangle((43.5, 43.5), 40, 40, fill=False, ec="white", lw=1))

    rec = fig.add_subplot(g[1]); rec.set_axis_off(); rec.set_xlim(0, n); rec.set_ylim(0, 1)
    for j, s in enumerate(lab):
        if s: rec.add_patch(plt.Rectangle((j, 0.1), 1.0, 0.55, color=BLUE if s == 1 else GREY, lw=0))
    for q in miles:
        if q in Q: rec.plot(Q.index(q) + 0.5, 0.88, "v", ms=4, color=INK)
    rec.text(-0.4, 0.38, "record", fontsize=8, color=SOFT, ha="right", va="center")

    tl = fig.add_subplot(g[2], facecolor=PAPER)
    top = max(ha.max(), 1)
    x = np.arange(n + 1); y = np.r_[ha, ha[-1]]
    tl.fill_between(x, y, step="post", color=ORANGE, alpha=0.18, lw=0); tl.step(x, y, where="post", color=ORANGE, lw=1.8)
    tl.text(-0.4, top * 0.5, "satellite", fontsize=8, color=SOFT, ha="right", va="center")
    tl.text(n, top * 1.02, f"{ha[-1]:.0f} ha changed" if ha[-1] >= 1 else "no lasting change", fontsize=8, color=SOFT, ha="right", va="bottom")
    tl.set_xlim(0, n); tl.set_ylim(0, top * 1.25); tl.set_yticks([])
    even = [i for i, q in enumerate(Q) if q.endswith("Q1") and int(q[:4]) % 2 == 0]
    tl.set_xticks(even, [Q[i][:4] for i in even]); tl.tick_params(length=0, labelsize=8)
    for s in ("top", "right", "left"): tl.spines[s].set_visible(False)
    cur = [a.axvline(0, color=INK, lw=0.8) for a in (rec, tl)]

    last = np.zeros((128, 128, 3))
    w = PillowWriter(fps=4)
    with w.saving(fig, dest, dpi=96):
        for t in range(n):
            r = rgb(X[t]); last = r if r is not None else last   # cloudy quarter: keep the last clear one
            im.set_data(last); ov.set_data(np.where((on <= t)[..., None], paint, 0))
            for c in cur: c.set_xdata([t + 0.5])
            when.set_text(f"{Q[t][:4]} Q{Q[t][-1]}")
            w.grab_frame()
        for _ in range(8): w.grab_frame()  # hold the last frame
    plt.close(fig)
    return dest


if __name__ == "__main__":
    a = sys.argv[1:]
    out = Path(a.pop(a.index("--out") + 1)) if "--out" in a else None
    sites = [s for s in a if s != "--out"]
    assert sites, __doc__
    for s in sites:
        dest = out / f"{s}.gif" if out else ROOT.parent / "dashboard" / "proof" / s / "timelapse.gif"
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(run(s, dest))
