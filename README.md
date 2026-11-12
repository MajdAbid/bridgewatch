# bridgewatch

Can free satellite images tell you whether a bridge in the US is being built or rebuilt, when the work started, and whether it is still going? This repository holds the code and labels behind that question, plus the saved features needed to rebuild every number below in about half an hour on a laptop.

Short answer: yes for new bridges, partly for dates and current status, no for rehab and deck work.

## Findings

All numbers are out of fold. Bridges are grouped into 2° map blocks, and each model is scored only on blocks it never trained on (5 folds, 5 repeats). The intervals are 90 % bootstrap intervals over bridges. They ignore spatial correlation, so they are if anything too narrow.

![AUC by group](figures/auc_by_group.png)

The final score ranks a construction site above a quiet bridge 90 % of the time (AUC 0.895, 1,391 labelled bridges). New bridges are the easy case (0.95). Rebuilds and deck work drop to 0.66, because most of that work happens on an existing structure that looks the same at 10 m. Over water the score is 0.83 against 0.91 over land. NY, NJ, CT and PA score lower (0.75) for the same reason: their positives are mostly rehab jobs.

![Operating numbers](figures/operating.png)

As a screening tool:

- With the "likely" band set at 90 % precision, it catches 75 % of construction sites.
- At 80 % recall, 87 % of flags are real across the US. In NY/NJ/CT/PA only 37 % are, against a base rate of 26 %.
- The start year is within one year of the public record for 47 % of dated bridges, and the end year for 60 %.
- The "active now" status (a radar alert, or the activity model above 0.5 in 2025 or 2026) shows 9 of 17 ongoing bridge jobs as active. It wrongly marks 20 of 182 finished bridges.

![Learning curve](figures/learning_curve.png)

More labels stopped helping at around 700 bridges. Going from 700 to 1,000 training bridges per fold left AUC at 0.87. The limit is the 10 m pixel. Better data would come from DOT permits and letting records, or sharper imagery, rather than more labels.

![30 reference projects](figures/gantt.png)

The 30 hand-picked reference projects in the New York area are the sanity check. Large land works such as Newark Terminal A, JFK Terminal One and the Portal North bridge show up while they are being built. Bridges rebuilt in place (Basilone, Route 72, Route 50) show nothing at all.

Things that did not work, so you don't have to try them: a transformer over 43 quarterly image tokens (AUC 0.818, worse than the annual model's 0.864), and dating single events from dense scene series (3 of 4 events missed by months). The OSCD-trained change detector gets test F1 0.55 (precision 0.75). Training from random weights gave F1 0.59 at precision 0.66; the tracker keeps the pretrained one because false alarms cost more than misses.

## Reproduce the numbers (quick path)

This path needs no accounts and no downloads. It starts from three feature files in `bridges/` that were computed from the imagery (see the full rebuild below).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python ./reproduce.sh
git diff --stat labels figures
```

`reproduce.sh` runs five scripts and then redraws the charts:

| Step | Script | Writes |
|---|---|---|
| Detector, 6 model variants, learning curve | `site_model.py` | `labels/site_eval.json`, `labels/site_scores.csv` |
| Precision and recall of the adopted variant | `experiments.py all+naip+s1` | `labels/experiments.json` |
| Per-year activity: onset, finish, status | `onset_model.py` | `labels/activity.csv`, `labels/onset_eval.json` |
| Final score (0.75 × detector rank + 0.25 × activity rank), bands, status | `monitor.py` | `labels/site_scores.csv`, `labels/monitor_eval.json` |
| 90 % intervals | `bootstrap_ci.py` | `labels/ci.json` |
| Charts | `figures.py` | `figures/*.png` |

Every model is seeded, so the files should come back identical or within a rounding step. The committed `labels/*.json` are the outputs the findings above were read from.

## Full rebuild from imagery

The quick path skips everything that touches imagery. To redo it all you need:

- A Google Cloud project with the Earth Engine API enabled. Export its id as `EE_PROJECT`; the first call opens a browser to sign in.
- About 40 GB of disk for `bridges/<site>/`.
- The OSCD dataset (Daudt et al. 2018) if you want to retrain the change detector.

NAIP aerial photos come from Microsoft Planetary Computer, which needs no account.

Run these in order. Each download script is resumable. Run them one at a time. Earth Engine throttles parallel requests, and it put this project's own account in restricted mode once.

```sh
export EE_PROJECT=your-project-id
python3 track_model.py <oscd_dir>    # change detector -> models/siam_oscd.pt
python3 track_data.py                # Sentinel-2 quarterly composites, AlphaEarth embeddings, NAIP pair per site
python3 s1_annual.py                 # Sentinel-1 radar, one stack per year
python3 track_new.py                 # lasting-change maps -> bridges/<site>/track/track.json
python3 site_features.py             # -> bridges/site_feats.npz
python3 naip_features.py             # DINOv2 change on the aerial photos -> bridges/naip_feats.npz
python3 recent.py                    # recent change -> labels/recent.csv
rm bridges/s1_feats.npz              # site_model.py rebuilds this radar summary from the new stacks
./reproduce.sh
python3 labels.py                    # tracker vs the 30 public timelines -> labels/eval.json
python3 dashboard_data.py            # dashboard data and pictures
python3 fetch_latest.py              # newest cloud-free Sentinel-2 pictures per site
```

`onset_model.py` compares its onset years against the rule-based onsets in `labels/dashboard/sites.json`, which `dashboard_data.py` writes. On a clean rebuild, run `dashboard_data.py` once more and then `onset_model.py` again to refresh that comparison.

## Where the labels come from

The labels are the part you can't regenerate by running code, so they are committed as they are.

- `labels/bridges.csv` lists 1,592 bridges of at least 150 m from the FHWA National Bridge Inventory: 638 built 2018 to 2025, 304 reconstructed in that window, and 650 untouched since 2005. `bridges_nbi.py` drew them from the yearly NBI text files at fhwa.dot.gov/bridge/nbi. The draw was done in several rounds, so treat the committed list as the site list.
- `labels/status_in/` and `labels/status_out/` hold the web check. Language-model agents with web search looked up each bridge for construction between 2016 and 2026, with start and end years and a source. `status_in` is what they were given and `status_out` is what they returned.
- `labels_bridges.py` merges both into `labels/bridge_labels.csv`: 777 construction, 618 quiet and 197 uncertain. Uncertain bridges are left out of training and scoring. 1,391 of the labelled bridges have imagery.
- `labels/timelines.json` holds public timelines for the 30 reference projects, collected from press releases. `labels.py` turns them into quarter-by-quarter labels.
- `labels/datacenters.csv` comes from a small pilot on Northern Virginia data centers (`dc_sites.py`, `dc_model.py`), labelled from OpenStreetMap and Dynamic World.

## Dashboard

`dashboard/index.html` is a static page over `labels/dashboard/*.json`. After `dashboard_data.py` and `fetch_latest.py` have written the pictures to `dashboard/proof/`, serve it from the repository root:

```sh
python3 -m http.server 8800    # then open http://localhost:8800/dashboard/
```

The pictures (about 650 MB) are not committed. Without them the scores, status and charts still load, but the picture panels stay empty.

## Files

| File | What it does |
|---|---|
| `fetch_naip.py` | Site list (30 reference projects, NBI bridges, data centers) and NAIP download |
| `fetch_dw.py` | Earth Engine login and Dynamic World thumbnails |
| `track_data.py`, `s1_annual.py` | Imagery per site on a 128 × 128 px, 10 m grid |
| `track_model.py`, `track.py`, `track_new.py` | OSCD change detector and the lasting-change step test |
| `site_features.py`, `naip_features.py` | Per-site features for the classifiers |
| `site_model.py`, `experiments.py` | Detector and model variants, block cross-validation |
| `onset_model.py`, `recent.py`, `monitor.py` | Activity by year, recent change, final score and status |
| `bootstrap_ci.py`, `figures.py` | Intervals and the charts in this README |
| `dashboard_data.py`, `fetch_latest.py` | Dashboard data and pictures |

## Limits

- The intervals resample bridges, not map blocks, so they are too narrow.
- Only 17 ongoing and 182 finished bridges have dates that let us check the "active now" status, so that recall (53 %) could be anywhere from about 35 % to 71 %.
- Labels from the web check carry whatever mistakes the agents made; they were not audited bridge by bridge.
- The OSCD detector was trained once per setting with one seed. The gap between pretrained and random weights is not significant.
