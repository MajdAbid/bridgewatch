"""README charts from the result files in labels/ -> figures/*.png. Usage: python3 figures.py"""
import json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

L, OUT = Path(__file__).parent / "labels", Path(__file__).parent / "figures"
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c3c2b7"  # validated pair (dataviz validate_palette.js, light surface)
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": INK, "text.color": INK, "font.size": 10, "axes.titlesize": 12,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 150, "savefig.bbox": "tight"})
J = lambda f: json.load(open(L / f))


def binom_ci(p, n, rng=np.random.default_rng(0)):
    v = rng.binomial(n, p, 2000) / n
    return np.percentile(v, [5, 95])


def dots(rows, title, xlabel, name, ref=None, xlim=(0, 1)):
    """rows: (label, value, lo, hi). One series, so no legend; the title names it."""
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.3))
    y = np.arange(len(rows))[::-1]
    for yi, (lbl, v, lo, hi) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color=BLUE, lw=2, solid_capstyle="round")
        ax.plot(v, yi, "o", ms=8, color=BLUE, mec=SURF, mew=2)
        ax.text(hi + 0.012, yi, f"{v:.2f}", va="center", color=INK2, fontsize=9)
    if ref is not None:
        ax.axvline(ref[0], color=MUTED, lw=1, ls="--"); ax.text(ref[0], y[0] + 0.6, ref[1], color=MUTED, fontsize=8, ha="center")
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(*xlim); ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_xlabel(xlabel); ax.set_title(title)
    fig.savefig(OUT / name); plt.close(fig)


def auc_by_group():
    c, g = J("ci.json")["auc"], J("site_eval.json")["group_sizes"]
    names = {"all": "All labelled bridges", "pos = NBI new": "New bridges vs quiet", "matched on length + region": "Matched on length and region",
             "NY NJ CT PA": "NY / NJ / CT / PA", "pos = reconstr./web": "Rebuilds and deck work vs quiet"}
    rows = [(f"{names[k]}  ({g[k][0]} / {g[k][1]})", c[k]["value"], *c[k]["ci90"]) for k in names]
    dots(rows, "How well the score ranks construction above quiet bridges",
         "AUC, out of fold with 2° map blocks held out; bars = 90 % bootstrap interval  (labels: construction / quiet sites)",
         "auc_by_group.png", ref=(0.5, "coin flip"), xlim=(0.4, 1.0))


def operating():
    c, o, m = J("ci.json"), J("onset_eval.json"), J("monitor_eval.json")["status_check"]["bridges"]
    on, fi = o["onset_within_1y"]["mean"], o["finish_within_1y"]["mean"]
    rows = [("Construction caught at 90 % precision", c["ops"]["rec@90prec_all"]["value"], *c["ops"]["rec@90prec_all"]["ci90"]),
            ("Flags that are real, all US (80 % recall)", c["ops"]["prec@80rec_all"]["value"], *c["ops"]["prec@80rec_all"]["ci90"]),
            ("Flags that are real, NY/NJ/CT/PA", c["ops"]["prec@80rec_NY NJ CT PA"]["value"], *c["ops"]["prec@80rec_NY NJ CT PA"]["ci90"]),
            (f"Start year within 1 year  (n={o['n_onset']})", on, *binom_ci(on, o["n_onset"])),
            (f"End year within 1 year  (n={o['n_finish']})", fi, *binom_ci(fi, o["n_finish"])),
            (f"Ongoing bridge jobs shown active  (n={m['ongoing']})", m["recall"], *c["status_combined"]["bridges"]["recall"]["ci90"]),
            (f"Finished bridges wrongly shown active  (n={m['finished']})", m["false_alarm"], *c["status_combined"]["bridges"]["false_alarm"]["ci90"])]
    dots(rows, "What a monitoring desk would get", "share; bars = 90 % bootstrap interval", "operating.png")


def learning_curve():
    lc = J("site_eval.json")["learning_curve"]; n = [int(k) for k in lc]; m = [lc[k]["mean"] for k in lc]; sd = [lc[k]["sd"] for k in lc]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(n, np.subtract(m, sd), np.add(m, sd), color=BLUE, alpha=0.15, lw=0)
    ax.plot(n, m, "-o", color=BLUE, lw=2, ms=6, mec=SURF, mew=2)
    ax.annotate(f"{m[-1]:.2f} at {n[-1]:,} bridges", (n[-1], m[-1]), (0, 12), textcoords="offset points", ha="center", color=INK2, fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(n, [f"{v:,}" for v in n]); ax.minorticks_off(); ax.set_ylim(0.65, 0.92)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.set_xlabel("training bridges per fold (log scale)"); ax.set_ylabel("AUC on held-out map blocks")
    ax.set_title("More labels stopped helping after about 700 bridges")
    fig.savefig(OUT / "learning_curve.png"); plt.close(fig)


def short(p, k=34):
    p = re.split(r" \(|:|,", p)[0]
    return p if len(p) <= k else p[:k - 1].rsplit(" ", 1)[0] + "…"


def gantt():
    E = J("eval.json"); Q, (a, b), thr = E["quarters"], E["eval_slice"], E["thr_ha"]
    S = sorted(((k, v) for k, v in E["sites"].items() if v["conf"] != "low"), key=lambda kv: kv[1]["project"])
    fig, ax = plt.subplots(figsize=(9, 0.36 * len(S) + 1.2))
    for i, (k, v) in enumerate(S):
        for j, s in enumerate(v["label"]):
            if s in (1, 2): ax.add_patch(plt.Rectangle((j, -i + 0.04), 0.92, 0.4, color=BLUE if s == 1 else GREY, lw=0))
            if a <= j < b and v["step_ha"][j] >= thr: ax.add_patch(plt.Rectangle((j, -i - 0.42), 0.92, 0.4, color=ORANGE, lw=0))
    ax.set_yticks([-i for i in range(len(S))], [short(v["project"]) for _, v in S], fontsize=7.5)
    ax.set_xticks([i for i, q in enumerate(Q) if q.endswith("Q1")], [q[:4] for q in Q if q.endswith("Q1")], fontsize=8)
    ax.set_xlim(0, len(Q)); ax.set_ylim(-len(S) + 0.4, 0.6); ax.tick_params(length=0)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(color=BLUE, label="under construction (public record)"), Patch(color=GREY, label="finished"),
                       Patch(color=ORANGE, label=f"satellite sees new lasting change (≥ {thr} ha)")], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8, frameon=False)
    ax.set_title(f"{len(S)} reference projects: public timeline (top bar) vs what Sentinel-2 saw (bottom bar)", pad=24)
    fig.savefig(OUT / "gantt.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    auc_by_group(); operating(); learning_curve(); gantt()
