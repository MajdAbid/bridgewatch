# Bridgewatch

Bridgewatch finds bridge construction in free satellite pictures. It scores 1,736 US sites for work between 2016 and 2026, estimates when that work happened, and puts the evidence on a map anyone can check.

[![The Bridgewatch map: monitored sites across the United States, coloured by what was seen at each one](figures/map.jpg)](https://majdabid.github.io/bridgewatch/)

**[Open the map](https://majdabid.github.io/bridgewatch/)** | [Download the data](data/bridgewatch.csv) | [Results](#results) | [Limitations](#limitations) | [Run the code](#run-the-code)

## What it sees

| Portal North Bridge, NJ | I-74 Mississippi River bridges, IA | Pearl City Viaduct, HI (missed) |
|:-:|:-:|:-:|
| ![Time-lapse of Portal North Bridge](figures/timelapse/portal_north.gif) | ![Time-lapse of the I-74 bridges](figures/timelapse/nbi_IA_000000000047291.gif) | ![Time-lapse of Pearl City Viaduct](figures/timelapse/nbi_HI_003000H10200922.gif) |

Each frame is one quarter of Sentinel-2 imagery. Colour marks ground that changed and stayed changed, from purple (2016) to yellow (2026). The white box is the 400 m area being scored. Below the image, the blue bar is the public construction record and the orange curve is the area of change detected.

New bridges stand out. Repairs to an existing bridge, like the one on the right, are usually missed. There are 23 time-lapses in [`figures/timelapse/`](figures/timelapse/).

## How it works

1. Collect ten years of Sentinel-2 (optical), Sentinel-1 (radar), NAIP (aerial) and AlphaEarth (embedding) data for a 1.28 km square around each site.
2. Find lasting change with a Siamese network trained on the OSCD change-detection dataset: ground that looks different for a full year after a date compared with the year before it.
3. Score each site with a classifier trained on bridges whose construction history is known, and estimate the chance of work in each year with a second model.
4. Combine both into one score. A site is `likely` above the score where 90 % of flags are right, `watch` above the score that catches 90 % of known construction, and `quiet` below that.

## Results

Tested on 1,391 bridges, always scoring a bridge with models that never saw its 2° map block.

| | Result | 90 % interval |
|---|---|---|
| **Construction ranked above no construction (AUC)** | | |
| All bridges | 0.90 | 0.88–0.91 |
| New bridges | 0.95 | 0.94–0.96 |
| Rehabilitation and deck work | 0.66 | 0.61–0.71 |
| Bridges matched on length and region | 0.84 | 0.81–0.86 |
| Bridges in NY, NJ, CT and PA | 0.75 | 0.70–0.80 |
| **Flags** | | |
| Construction found when 90 % of flags are right | 75 % | 71–80 % |
| Ongoing projects shown as active | 9 of 17 | 35–71 % |
| Finished bridges wrongly shown as active | 20 of 182 | 8–15 % |
| **Dates** | | |
| Start year within one year | 47 % | |

The overall figure flatters the method. The sample has many long new bridges, which are easy to see from space. The matched and four-state rows are a fairer guide to how it does on an ordinary bridge.

Work on an existing deck is hard to see because the deck is only one to three pixels wide at 10 m resolution. Accuracy levels off at about 700 training bridges, so sharper imagery would probably help more than extra labels.

<details>
<summary>Reference projects: public record against satellite</summary>

![Timelines of 26 large New York area projects, with quarters of detected change below each public record](figures/gantt.png)

</details>

## Data

[`data/bridgewatch.csv`](data/bridgewatch.csv): 1,741 sites, one row each, with labels, sources and model outputs. Five have no satellite features and are not on the map.

| `kind` | Sites | Label source |
|---|---|---|
| `bridge` | 1,592 | National Bridge Inventory, verified against web sources |
| `reference project` | 30 | Press-release timelines |
| `data center` | 119 | Dynamic World land cover, 2016 vs 2025 |

## Limitations

- Language-model agents checked the bridge records against web sources. Nobody has audited them by hand, so some labels are wrong.
- The intervals resample sites, not map blocks, so they are too narrow. The weight that combines the two models was picked on the same held-out scores, which also makes the results slightly optimistic.
- Data-center labels come from Sentinel-2, as do the model inputs. Treat those results as an upper bound.
- This is a snapshot up to October 2026, not a live feed. Look at the pictures before relying on a flag, and do not use it for safety decisions.

## Run the code

### Reproduce the results

This needs no accounts or imagery. It runs from the saved features in `bridges/` in about 40 minutes on a laptop CPU.

```sh
git clone --single-branch https://github.com/MajdAbid/bridgewatch.git && cd bridgewatch
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
PY=.venv/bin/python ./reproduce.sh
```

`reproduce.sh` runs `site_model.py`, `experiments.py`, `onset_model.py`, `monitor.py`, `bootstrap_ci.py`, `export_csv.py` and `figures.py`, and rewrites `labels/`, `data/` and `figures/gantt.png`. Models are seeded, but results shift slightly between library versions. A clean run with PyTorch 2.16 moved no accuracy score (AUC) in the results table by more than 0.005. It changed the band of 51 sites and the status of 55, out of 1,736.

### Rebuild from imagery

Requires a Google Cloud project with the Earth Engine API (`EE_PROJECT`), about 40 GB of disk, and the OSCD dataset to retrain the change detector. Run downloads one at a time; each is resumable.

```sh
export EE_PROJECT=your-project-id
python3 track_model.py <oscd_dir>   # change detector
python3 track_data.py               # Sentinel-2, AlphaEarth, NAIP per site
python3 s1_annual.py                # Sentinel-1
python3 track_new.py                # lasting-change maps
python3 site_features.py && python3 naip_features.py && python3 recent.py
rm bridges/s1_feats.npz && ./reproduce.sh
python3 animate.py --out figures/timelapse <site> ...
```

### Run the map yourself

The map and its pictures (about 290 MB) are on the `gh-pages` branch:

```sh
git clone --depth 1 -b gh-pages https://github.com/MajdAbid/bridgewatch.git bridgewatch-map
python3 -m http.server -d bridgewatch-map 8800   # open http://localhost:8800
```

To rebuild it after "Rebuild from imagery", run `dashboard_data.py`, `fetch_latest.py`, `dashboard_data.py` again to pick up the new dates, then `build_site.py`, which writes `_site/`.

### Code

| File | Purpose |
|---|---|
| `fetch_naip.py`, `fetch_dw.py` | Site list, NAIP download, Earth Engine login |
| `track_data.py`, `s1_annual.py` | Imagery per site (128 × 128 px, 10 m) |
| `track_model.py`, `track.py`, `track_new.py` | OSCD change detector and lasting-change test |
| `site_features.py`, `naip_features.py` | Per-site features |
| `site_model.py`, `experiments.py` | Detector, model variants, block cross-validation |
| `onset_model.py`, `recent.py`, `monitor.py` | Activity by year, final score, status |
| `bootstrap_ci.py`, `export_csv.py` | Intervals, CSV export |
| `animate.py`, `figures.py` | Time-lapses, reference-project chart |
| `bridges_nbi.py`, `labels_bridges.py`, `labels.py` | Label construction |
| `dc_sites.py`, `dc_model.py` | Data-center test |
| `dashboard_data.py`, `fetch_latest.py` | Site data and pictures for the map |
| `build_site.py`, `dashboard/` | The public map |

<details>
<summary>CSV columns</summary>

| Column | Description |
|---|---|
| `site`, `kind`, `name`, `state`, `lat`, `lon` | Identity and location (WGS84) |
| `cv_block` | 2° cross-validation block |
| `label` | `construction`, `none` or `uncertain` (2016–2026) |
| `label_source`, `confidence`, `sources` | Label provenance; source URLs separated by ` \| ` |
| `work_type`, `start`, `end` | Type and dates of work, where known |
| `length_m`, `carries`, `crosses`, `year_built`, `year_reconstructed`, `nbi_class` | National Bridge Inventory fields (bridges only) |
| `has_imagery` | 1 if satellite features exist |
| `score`, `band` | Construction score (0–1, based on ranks, not a probability); `likely` at 90 % precision, `watch` at 90 % recall, else `quiet` |
| `status`, `onset`, `finish` | `active now`, `started recently`, `completed` or `quiet`; estimated start and end year |
| `p_active_2016` … `p_active_2026` | Probability that work was active in each year |

The bridge benchmark is `kind == "bridge"`, `label != "uncertain"`, `has_imagery == 1` (1,391 sites).

</details>

## License and credits

The code is under the [MIT License](LICENSE). The data keeps its sources' terms:

- Contains modified Copernicus Sentinel data 2016–2026.
- Aerial photos: USDA National Agriculture Imagery Program (NAIP). Map imagery: USGS The National Map.
- Bridges: FHWA National Bridge Inventory.
- Data-center labels: Dynamic World, by Google and World Resources Institute (CC BY 4.0).
- Data-center locations (`labels/dc/osm_dc.json`): © OpenStreetMap contributors (ODbL).
