"""One label per NBI bridge site: labels/bridges.csv (NBI) + labels/status_out/*.json (web check by agents) -> labels/bridge_labels.csv
label  1  construction 2016-2026: NBI built 2018-2025, or web-confirmed (a source, confidence medium/high)
       0  no construction: NBI stable and the web check (if any) didn't find work
      -1  uncertain: NBI reconstruction without web confirmation, or NBI stable but the web found some work
A web 'construction' with no source is not evidence (one agent copied NBI years into it)."""
import csv, glob, json
from collections import Counter
from pathlib import Path

L = Path(__file__).parent / "labels"


def main():
    web = {o["site"]: o for f in sorted(glob.glob(str(L / "status_out" / "batch_*.json"))) for o in json.load(open(f))}
    rows = []
    for r in csv.DictReader(open(L / "bridges.csv")):
        w = web.get(r["site"], {})
        confirmed = w.get("status") == "construction_in_window" and bool(w.get("sources")) and w.get("confidence") != "low"
        some_work = w.get("status") == "construction_in_window"
        if r["cls"] == "new" or confirmed:
            label, why = 1, "nbi_new+web" if r["cls"] == "new" and confirmed else "nbi_new" if r["cls"] == "new" else "web"
        elif r["cls"] == "stable" and not some_work:
            label, why = 0, "nbi_stable+web_none" if w else "nbi_stable"
        else:
            label, why = -1, "web_found_work_on_stable" if r["cls"] == "stable" else "nbi_reconstructed_unconfirmed"
        rows.append(dict(site=r["site"], state=r["state"], lat=r["lat"], lon=r["lon"], length_m=r["length_m"], nbi_cls=r["cls"],
                         year_built=r["year_built"], year_reconstructed=r["year_reconstructed"], name=w.get("name") or f"{r['carries']} over {r['crosses']}",
                         web_status=w.get("status", "not_checked"), work_type=w.get("work_type") or "", start=w.get("start") or "", end=w.get("end") or "",
                         confidence=w.get("confidence", ""), sources=" ".join(w.get("sources") or []), label=label, label_source=why))
    with open(L / "bridge_labels.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(len(rows), "sites", Counter(r["label"] for r in rows), Counter(r["label_source"] for r in rows))
    print("with web start date:", sum(bool(r["start"]) and r["label"] == 1 for r in rows), " with end date:", sum(bool(r["end"]) and r["label"] == 1 for r in rows))


if __name__ == "__main__":
    main()
