"""Run track.track() on every site whose inputs are complete and that has no track.json yet (resumable).
Usage: .venv/bin/python track_new.py"""
import time
import track
from fetch_naip import ROOT

m = track.load_model().to(track.DEV).eval()
for d in sorted(ROOT.glob("*/track")):
    if (d / "track.json").exists() or not (d / "ae_annual.npz").exists() or not (d / "s2_quarterly.npz").exists():
        continue
    t = time.time()
    try:
        print(d.parent.name, track.track(d.parent.name, m)["lasting_area_m2"], f"{time.time() - t:.1f}s", flush=True)
    except Exception as e:
        print(d.parent.name, "failed", e, flush=True)
