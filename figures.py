"""Reference-project chart for the README: public timeline vs what Sentinel-2 saw -> figures/gantt.png. Usage: python3 figures.py"""
import json, re
from pathlib import Path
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
    gantt()
