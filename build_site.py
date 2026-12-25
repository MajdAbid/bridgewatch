"""Build the public dashboard into _site/ (static files, any web host will do).

    python3 build_site.py [proof_dir]        # default: dashboard/proof, written by dashboard_data.py and fetch_latest.py
    python3 -m http.server -d _site 8800     # then open http://localhost:8800

Copies dashboard/ and labels/dashboard/sites.json, and converts each site's pictures to WebP (about a third of the size)."""
import json, shutil, sys
from multiprocessing import Pool
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "_site"
LOSSLESS = {"change", "raw"}  # flat-colour maps, enlarged 3x with nearest neighbour: stored at native size


def convert(job):
    src, dst = job
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst.stat().st_size
    img = Image.open(src).convert("RGB")
    if src.stem in LOSSLESS:
        img.resize((img.width // 3, img.height // 3), Image.NEAREST).save(dst, lossless=True, method=4)
    else:
        img.save(dst, quality=70, method=4)
    return dst.stat().st_size


def main():
    proof = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else HERE / "dashboard" / "proof"
    if not proof.is_dir():
        sys.exit(f"No pictures in {proof}. They are not in the repository: see 'Run the map yourself' in README.md.")
    sites = json.load(open(HERE / "labels/dashboard/sites.json"))
    jobs = []
    for s in sites:
        d = OUT / "images" / s["site"]
        d.mkdir(parents=True, exist_ok=True)
        names = ["strip.jpg", "change.png", "raw.png"] + (["naip_a.jpg", "naip_b.jpg"] if s["naip_first"] else [])
        dates = ([s["latest_year_before"]] if s["latest_year_before"] else []) + s["latest_dates"][:1]
        for n in names + [f"latest_{t}.jpg" for t in dates]:
            src = proof / s["site"] / n
            if src.exists():
                jobs.append((src, d / (src.stem + ".webp")))
            else:
                print("missing", src)
    with Pool(4) as pool:
        size = sum(pool.imap_unordered(convert, jobs, chunksize=64))
    for f in ("index.html", "style.css", "app.js"):
        shutil.copy(HERE / "dashboard" / f, OUT / f)
    (OUT / "data").mkdir(exist_ok=True)
    json.dump(sites, open(OUT / "data" / "sites.json", "w"), separators=(",", ":"))
    (OUT / ".nojekyll").touch()
    print(f"{len(sites)} sites, {len(jobs)} pictures, {size / 1e6:.0f} MB -> {OUT}")


if __name__ == "__main__":
    main()
