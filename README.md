# projectwatch

Can free satellite images tell you whether a construction project is under way, when it started, and whether it is still going? Bridges are the main test: 1,592 of them across the US, each checked against public records. Thirty large New York-area projects (airport terminals, ports, rail and road bridges) and 119 Northern Virginia data centers show how far the method carries beyond bridges. The repository holds the labels, the code and one CSV with every site. A laptop rebuilds every number below in about 40 minutes.

Short answer: yes for new bridges and big earthworks, partly for dates and current status, no for repairs to a structure that already stands.

| | |
|---|---|
| ![Portal North Bridge](figures/timelapse/portal_north.gif) | ![Marc Basnight Bridge](figures/timelapse/nbi_NC_000000000550071.gif) |
| ![Mario Cuomo Bridge](figures/timelapse/mario_cuomo_bridge.gif) | ![K-13 over Tuttle Creek Lake](figures/timelapse/nbi_KS_CEPMRKKS0000004.gif) |

Each GIF steps through Sentinel-2 one quarter at a time, 2016 to 2026. Ground that changed for good is painted in when the change starts, purple for 2016 through yellow for 2026. The blue bar is the public record of construction (grey once finished) and the orange curve is the area the satellite saw change. Three of the four are hits. The fourth, K-13 in Kansas, is a deck job the satellite missed: the only change it found is on the lake shore, outside the 400 m box around the bridge.

## All time-lapses

All 23 GIFs are in [`figures/timelapse/`](figures/timelapse/). `animate.py` makes one for any site in the CSV once its imagery is downloaded.

**New York-area reference projects:** [Portal North Bridge](figures/timelapse/portal_north.gif), [Goethals Bridge replacement](figures/timelapse/goethals_bridge.gif), [Bayonne Bridge Navigational Clearance Program](figures/timelapse/bayonne_bridge.gif), [Kosciuszko Bridge replacement](figures/timelapse/kosciuszko_bridge.gif), [Governor Mario M. Cuomo Bridge](figures/timelapse/mario_cuomo_bridge.gif), [Newark Bay Bridge replacement](figures/timelapse/newark_bay.gif), [Delaware River-Turnpike Toll Bridge replacement](figures/timelapse/i95_delaware.gif), [Mill Basin Bridge replacement](figures/timelapse/mill_basin_bridge.gif), [Hunts Point Interstate Access Improvement Project](figures/timelapse/hunts_point.gif), [Route 72 Manahawkin Bay Bridges](figures/timelapse/route72_manahawkin.gif), [Basilone Memorial Bridge reconstruction](figures/timelapse/basilone_raritan.gif), [Route 50 bridge over the Tuckahoe River](figures/timelapse/route50_capemay.gif), [Route 82](figures/timelapse/route82_rahway.gif), [Route 208](figures/timelapse/route208_fairlawn.gif).

**New and replaced bridges elsewhere (scored likely):** [Marc Basnight Bridge, NC](figures/timelapse/nbi_NC_000000000550071.gif), [FM 897 bridge over Lower Bois d'Arc Creek Reservoir, TX](figures/timelapse/nbi_TX_010750117501002.gif), [FM 110 North bridge over SH 21, TX](figures/timelapse/nbi_TX_141060041702003.gif), [I-74 Mississippi River bridges, IA](figures/timelapse/nbi_IA_000000000047291.gif), [Long Creek Bridge, MO](figures/timelapse/nbi_MO_36753.gif), [I-64 westbound High Rise bridge over Southern Branch Elizabeth River, VA](figures/timelapse/nbi_VA_000000000030831.gif).

**Repairs the satellite missed (scored quiet):** [K-13, KS](figures/timelapse/nbi_KS_CEPMRKKS0000004.gif), [H-1 Freeway Pearl City Viaduct, HI](figures/timelapse/nbi_HI_003000H10200922.gif), [Route 36 bridge over Norfolk Southern / Everett RR, PA](figures/timelapse/nbi_PA_000000000005556.gif).

## Findings

The numbers in this section are for bridges. All are out of fold. Bridges are grouped into 2° map blocks, and a model is scored only on blocks it never trained on (5 folds, 5 repeats). The ranges are 90 % bootstrap intervals over bridges. They ignore spatial correlation, so they are if anything too narrow.

| Question | Result | 90 % range |
|---|---|---|
| Ranks a construction site above a quiet bridge (AUC, all 1,391 labelled) | 0.90 | 0.88–0.91 |
| Same, new bridges only | 0.95 | 0.94–0.96 |
| Same, rebuilds and deck work only | 0.66 | 0.61–0.71 |
| Same, NY / NJ / CT / PA | 0.75 | 0.70–0.80 |
| Construction caught while 90 % of "likely" flags are real | 75 % | 71–80 % |
| Flags that are real at 80 % recall, NY / NJ / CT / PA (base rate 26 %) | 37 % | 30–45 % |
| Start year within one year of the record (276 dated bridges) | 47 % | |
| End year within one year of the record (243 dated bridges) | 60 % | |
| Ongoing bridge jobs shown as active now | 9 of 17 | 35–71 % |
| Finished bridges wrongly shown as active | 20 of 182 | 8–15 % |

New bridges are easy because a deck appears where there was none. Rehab and deck work happen on a structure that looks the same from 10 m up, and that explains most of the misses. NY, NJ, CT and PA score lower because more of their jobs are rehab. More labels stopped helping at about 700 bridges (AUC 0.87 at both 700 and 1,000 training bridges), so the limit is the pixel size, not the amount of training data.

![30 reference projects](figures/gantt.png)

The 30 New York-area reference projects are the hand-checked sanity test: top bar the public record, bottom bar the quarters where the satellite saw new lasting change. Large land works like Newark Terminal A and JFK Terminal One light up while they are built. Bridges rebuilt in place (Basilone, Route 72, Route 50) show nothing.

What did not work: a transformer over 43 quarterly image tokens (AUC 0.818, below the annual model's 0.864), and dating single events from dense scene series (3 of 4 events missed by months). The OSCD-trained change detector reaches test F1 0.55 at precision 0.75. Training from random weights gave F1 0.59 at precision 0.66; the tracker keeps the pretrained one because false alarms cost more than misses.

## Data

Every site is one row of [`data/projectwatch.csv`](data/projectwatch.csv), 1,741 rows in plain CSV. The `kind` column says which group a row belongs to:

| `kind` | Rows | Label from |
|---|---|---|
| `bridge` | 1,592 | National Bridge Inventory, checked on the web (777 construction, 618 none, 197 uncertain) |
| `reference project` | 30 | Press-release timelines (25 with construction since 2016) |
| `data center` | 119 | Dynamic World land cover, 2016 vs 2025 (76 new, 31 unchanged, 12 mixed) |

```python
import pandas as pd
df = pd.read_csv("data/projectwatch.csv")
bench = df[(df.kind == "bridge") & (df.label != "uncertain") & (df.has_imagery == 1)]   # the 1,391 bridges behind the numbers above
```

Columns that don't apply to a kind are empty, for example the NBI fields for data centers.

| Column | Meaning |
|---|---|
| `site` | Id: `nbi_<state>_<NBI structure number>` for bridges, `dc_<OSM id>` for data centers, a short name for reference projects |
| `kind` | `bridge`, `reference project` or `data center` |
| `name`, `state`, `lat`, `lon` | Name and location (WGS84) |
| `cv_block` | 2° map block used for cross-validation; hold out whole blocks to compare with the numbers above |
| `length_m`, `carries`, `crosses`, `year_built`, `year_reconstructed` | From the FHWA National Bridge Inventory |
| `nbi_class` | Bridges: `new` (built 2018–2025), `reconstructed` (2018–2025) or `stable` (untouched since 2005), from the NBI |
| `label` | `construction`, `none` or `uncertain` (2016–2026) |
| `label_source` | How the label was reached: for bridges `nbi_new`, `nbi_new+web`, `web`, `nbi_stable+web_none` and so on; `press releases`; `dynamic_world` |
| `work_type` | Bridges, from the web check: `new_bridge`, `replacement`, `rehabilitation`, `deck`, `deck_replacement`, `widening`, `other` |
| `start`, `end` | Start and end of work from the web check or the press releases (as precise as the source gives it; empty for data centers) |
| `confidence`, `sources` | Confidence of the label and its source URLs, separated by ` \| ` |
| `has_imagery` | 1 if the site has satellite features (5 sites have none) |
| `score` | Final construction score, 0 to 1 (out of fold for labelled bridges; the other sites are scored by models that never saw them) |
| `band` | `likely` (90 % precision), `watch` (90 % recall) or `quiet` |
| `status` | `active now`, `started recently`, `completed` or `quiet` |
| `onset`, `finish` | Year the activity model puts the start and end of work |
| `p_active_2016` … `p_active_2026` | Activity model's probability that work was going on that year |

`export_csv.py` rebuilds the file from `labels/`, using only the standard library.

## Reproduce the numbers

This path needs no accounts and no downloads. It starts from three feature files in `bridges/` that were computed from the imagery.

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python ./reproduce.sh
git diff --stat labels data figures
```

| Step | Script | Writes |
|---|---|---|
| Detector, 6 model variants, learning curve | `site_model.py` | `labels/site_eval.json`, `labels/site_scores.csv` |
| Precision and recall of the adopted variant | `experiments.py all+naip+s1` | `labels/experiments.json` |
| Per-year activity: onset, finish, status | `onset_model.py` | `labels/activity.csv`, `labels/onset_eval.json` |
| Final score (0.75 × detector rank + 0.25 × activity rank), bands, status | `monitor.py` | `labels/site_scores.csv`, `labels/monitor_eval.json` |
| 90 % intervals | `bootstrap_ci.py` | `labels/ci.json` |
| The CSV | `export_csv.py` | `data/projectwatch.csv` |
| Reference-project chart | `figures.py` | `figures/gantt.png` |

Every model is seeded. A clean run on a fresh clone gave back every committed number unchanged.

## Full rebuild from imagery

You need a Google Cloud project with the Earth Engine API enabled (export its id as `EE_PROJECT`; the first call opens a browser to sign in), about 40 GB of disk, and the OSCD dataset (Daudt et al. 2018) to retrain the change detector. NAIP aerial photos come from Microsoft Planetary Computer, which needs no account.

Run the steps in order and one at a time. Each download is resumable. Earth Engine throttles parallel requests, and it put this project's account in restricted mode once.

```sh
export EE_PROJECT=your-project-id
python3 track_model.py <oscd_dir>    # change detector -> models/siam_oscd.pt
python3 track_data.py                # Sentinel-2 quarterly composites, AlphaEarth embeddings, NAIP pair per site
python3 s1_annual.py                 # Sentinel-1 radar, one stack per year
python3 track_new.py                 # lasting-change maps -> bridges/<site>/track/
python3 site_features.py             # -> bridges/site_feats.npz
python3 naip_features.py             # DINOv2 change on the aerial photos -> bridges/naip_feats.npz
python3 recent.py                    # recent change -> labels/recent.csv
rm bridges/s1_feats.npz              # site_model.py rebuilds this radar summary from the new stacks
./reproduce.sh
python3 labels.py                    # tracker vs the 30 public timelines -> labels/eval.json
python3 animate.py --out figures/timelapse portal_north mario_cuomo_bridge   # time-lapse GIFs, any site
python3 dashboard_data.py            # dashboard data and pictures
python3 fetch_latest.py              # newest cloud-free Sentinel-2 pictures per site
```

## Where the labels come from

The labels cannot be regenerated by running code, so they are committed as they are.

- `labels/bridges.csv`: 1,592 bridges of at least 150 m from the FHWA National Bridge Inventory, 638 built 2018 to 2025, 304 reconstructed in that window and 650 untouched since 2005. `bridges_nbi.py` drew them from the yearly NBI files at fhwa.dot.gov/bridge/nbi in several rounds, so treat the committed list as the site list.
- `labels/status_in/`, `labels/status_out/`: the web check. Language-model agents with web search looked up each bridge for construction between 2016 and 2026 and returned start and end dates with a source. `status_in` is what they were given and `status_out` what they returned.
- `labels_bridges.py` merges the two into `labels/bridge_labels.csv`: 777 construction, 618 none and 197 uncertain. Uncertain bridges are left out of training and scoring.
- `labels/timelines.json`: press-release timelines for the 30 reference projects, turned into quarterly labels by `labels.py`.
- `labels/datacenters.csv`: the data-center side test below.

## Side test: data centers

Does the method work on other kinds of construction? To check, we took 119 data-center sites in Northern Virginia that OpenStreetMap volunteers had tagged. Google's Dynamic World land-cover map supplied the label: a site counts as new when it was mostly open land in 2016 and mostly built up by 2025. That gave 76 new, 31 unchanged and 12 mixed sites; the mixed ones are left out.

The bridge model, applied without retraining, ranked new data centers above unchanged ones 90 % of the time (AUC 0.90). The untrained change tracker alone reached 0.97, and a model trained on bridges plus data centers 0.96. Take these numbers as an upper bound. Dynamic World is made from the same Sentinel-2 images the models use, so the label and the detector partly see the same thing. `dc_sites.py` builds the site list and `dc_model.py` the scores (`labels/dc_eval.json`).

## Dashboard

`dashboard/index.html` is a static page over `labels/dashboard/*.json`. Once `dashboard_data.py`, `fetch_latest.py` and `animate.py` have written pictures to `dashboard/proof/`, serve the repository root with `python3 -m http.server 8800` and open http://localhost:8800/dashboard/. The pictures (about 650 MB) are not committed.

## Files

| File | What it does |
|---|---|
| `fetch_naip.py` | Site list (reference projects, NBI bridges, data centers) and NAIP download |
| `fetch_dw.py` | Earth Engine login |
| `track_data.py`, `s1_annual.py` | Imagery per site on a 128 × 128 px, 10 m grid |
| `track_model.py`, `track.py`, `track_new.py` | OSCD change detector and the lasting-change step test |
| `site_features.py`, `naip_features.py` | Per-site features for the classifiers |
| `site_model.py`, `experiments.py` | Detector and model variants, block cross-validation |
| `onset_model.py`, `recent.py`, `monitor.py` | Activity by year, recent change, final score and status |
| `bootstrap_ci.py` | 90 % intervals |
| `export_csv.py` | `data/projectwatch.csv` |
| `animate.py`, `figures.py` | Time-lapse GIFs and the reference-project chart |
| `dashboard_data.py`, `fetch_latest.py` | Dashboard data and pictures |

## Limits

- The intervals resample bridges, not map blocks, so they are too narrow.
- Only 17 ongoing and 182 finished bridges have dates that let us check the "active now" status, so that recall could be anywhere from about 35 % to 71 %.
- The web-check labels carry whatever mistakes the agents made; nobody has audited them bridge by bridge.
- The OSCD detector was trained once per setting with one seed, so the gap between pretrained and random weights is not significant.
