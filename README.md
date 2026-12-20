# River nitrate from high-frequency sensors

[![tests](https://github.com/Kourosh-Sarhadi/river-nitrate-sensors/actions/workflows/tests.yml/badge.svg)](https://github.com/Kourosh-Sarhadi/river-nitrate-sensors/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://river-nitrate-sensors.streamlit.app/)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-regional%20model-189FDD)](https://xgboost.readthedocs.io/)
[![Data: USGS](https://img.shields.io/badge/data-USGS%20Water%20Data%20API-2E7D32)](https://api.waterdata.usgs.gov/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/Kourosh-Sarhadi/river-nitrate-sensors)](https://github.com/Kourosh-Sarhadi/river-nitrate-sensors/commits/main)

How does river nitrate respond to storms, how well can it be predicted day by day, and how wrong are
annual loads computed from monthly samples? This project answers these questions with daily and
15-minute nitrate records from 52 USGS optical sensor sites, mostly in the US Midwest and Florida.

| Question | Data | Main result |
|---|---|---|
| 1. Storm and seasonal C-Q behaviour | 7,752 storm events at 39 rivers; C-Q slopes at 52 sites | In most Midwest rivers nitrate peaks after discharge (anticlockwise loops). Rivers with more tile-drained cropland have steeper C-Q slopes. |
| 2. Daily prediction | 31 rivers, three tests | The regional LSTM is the most accurate model in all three tests (median KGE 0.73 on the last three years, against 0.67 for XGBoost and 0.48 for WRTDS). |
| 3. Annual loads from monthly samples | 183 sensor site-years, 100 sampling designs each | Median error is 5% for linear interpolation and 9% for WRTDS. WRTDS can fail badly in small flashy streams (+200% at one site). |

See [docs/STUDY_DESIGN.md](docs/STUDY_DESIGN.md) for the design, the choices made during
implementation and the references.

## 1. Concentration-discharge behaviour

Storm events are separated from the 15-minute discharge record. For each event, two indices are
computed: the hysteresis index (HI; positive when concentration peaks before discharge) and the
flushing index (FI; positive when the storm raises concentration). Thirteen sites are left out of the
event analysis. Nine have flow driven by tides, pumps, gates or locks. Four have too few events:
three spring-fed sites with steady flow, and the Mississippi at Baton Rouge, where discharge never
rises fast enough to count as an event (1.5 times the pre-event flow within five days).

![Hysteresis and flushing indices](results/figures/cq_hysteresis_flushing.png)

- In 22 of the 25 Midwest rivers of the modelling set, nitrate peaks after discharge (median HI
  below 0). This fits delayed delivery through tile drains and shallow groundwater, not wash-off near
  the channel. About half of them (12) also flush nitrate during storms (median FI above 0.1).
- Small agricultural streams in Maryland and Pennsylvania behave the other way. Storm water dilutes
  their high, groundwater-fed nitrate (Chesterville Branch: FI -0.88).
- Over the whole record, the C-Q slope b rises with the share of tile-drained land (Spearman
  ρ = 0.55, p < 0.001, 41 rivers), and also with fertiliser input and cropland.

![C-Q slope and tile drainage](results/figures/cq_slope_drainage.png)

- C-Q slopes are steepest in summer and autumn, and storms flush most nitrate in spring
  ([seasons](results/figures/cq_seasons.png), [map](results/figures/cq_map.png)).
- A random forest on 22 basin attributes explains part of the differences between sites
  (leave-one-site-out R² = 0.45 for b, 0.36 for HI, 0.20 for FI;
  [SHAP ranking](results/figures/cq_controls.png)). Elevation ranks first for b and HI, but it mostly
  separates low-lying Florida from the Midwest. With about 40 sites, the ranking should be read as
  description, not as cause.

## 2. Predicting daily nitrate

| Model | Type | Inputs |
|---|---|---|
| WRTDS | one weighted regression per site (Hirsch et al., 2010), written in Python here | daily discharge, date |
| XGBoost | one regional model | discharge history, antecedent precipitation and temperature, season, basin attributes |
| LSTM | one regional network (PyTorch), 365-day input sequences, mean of 3 seeds | discharge, precipitation, Tmax, Tmin, season, basin attributes |

![Model skill](results/figures/models_skill.png)

| Test | WRTDS | XGBoost | LSTM |
|---|---|---|---|
| Temporal (last 3 years of each record) | 0.48 | 0.67 | **0.73** |
| Gap filling (hidden 2-8 week blocks) | 0.68 | 0.80 | **0.83** |
| Sites without sensors (site-held-out folds) | not possible | 0.41 | **0.48** |

Median KGE over sites. Within each test, all models are scored on the same days.

- WRTDS loses most in the temporal test, because its time trend has to be extrapolated. The
  regional models learn how nitrate depends on recent discharge and weather, and that carries over
  to new years.
- For rivers without a sensor, the LSTM is still useful at many sites, but the level of
  nitrate at an unseen river is hard to predict (median percent bias +2% for the LSTM, +13% for
  XGBoost; KGE below 0 at 8 of 31 sites for the LSTM and 10 for XGBoost).

![Example test period](results/figures/models_example.png)

## 3. Annual loads from monthly samples

The sensor records are the reference. From each one, monthly "grab samples" were drawn 100 times
(one random day per month), and annual loads were estimated from them as an agency would.

![Load errors](results/figures/loads_error_methods.png)

- Linear interpolation between samples (median absolute error 5%) does better than WRTDS fitted to
  the same samples (9%). WRTDS errors also have a long upper tail. In the smallest, flashiest stream
  (School Branch, Indiana, 9 km²), WRTDS overestimates loads by about 200%. Its C-Q relation is
  fitted mostly at low flow and then extrapolated to storm flows the samples never caught.
- The regional LSTM on its own, without local samples, misses annual loads by a median of 30%.
  Rescaled with the site's monthly samples it reaches 5% and has the smallest bias (+0.4%).
  However, it beats interpolation at only half of the sites.
- Errors grow with the share of the annual load carried by the top 10% of days (Spearman ρ = 0.49
  for both interpolation and WRTDS), i.e. with the storm loads a monthly schedule misses. Basin size
  alone is a weaker predictor ([figure](results/figures/loads_error_controls.png)).

## Limits

- Sites are clustered in the Midwest and Florida, so the results describe those settings.
- Annual loads are compared only for calendar years with at least 330 days of sensor data. Years
  with long winter gaps are left out, and these may be the years when monthly sampling does worst.
- Simulated grab samples are daily means of the sensor record, not instantaneous samples. Lab and
  sensor errors are therefore not part of the error estimates.
- The most recent data are provisional and may still change.

## Interactive dashboard

Live at **https://river-nitrate-sensors.streamlit.app/**, or locally with:

```
streamlit run dashboard/app.py
```

Pick a river to see its nitrate and discharge record with the predictions of the three models,
browse its storm events and their C-Q loops, and compare all sites on a map. The dashboard reads a
12 MB bundle in `dashboard/data/` that is part of the repository, so it runs right after cloning.

## Reproducing the results

```
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -e .
```

| Step | Script | Output |
|---|---|---|
| Sites and daily records | `select_sites.py` | `data/processed/sites.csv` |
| Basin boundaries and attributes | `download_basins.py` | NLDI polygons, StreamCat attributes |
| Basin weather | `download_gridmet.py` | gridMET precipitation and temperature (~2.8 GB transfer) |
| 15-minute records | `download_continuous.py` | nitrate and discharge (~1.7 GB transfer) |
| Cleaning | `clean_continuous.py` | despiked records on a regular grid |
| Storm events and C-Q slopes | `analyze_cq.py`, `plot_cq.py` | `results/cq/` |
| Controls, seasons, maps | `cq_controls.py` | `results/cq/controls_*.csv` |
| Modelling dataset and tests | `build_dataset.py` | daily frames, `splits.csv` |
| Models | `run_wrtds.py`, `run_xgboost.py`, `run_lstm.py` | `results/models/predictions_*.parquet` |
| Evaluation | `evaluate_models.py` | `results/models/metrics*.csv` |
| Loads | `run_loads.py`, `plot_loads.py` | `results/loads/` |
| Dashboard bundle | `build_dashboard_data.py` | `dashboard/data/` |

All scripts are in `scripts/` and read `configs/data.yaml` and `configs/models.yaml`. In practice,
the 15-minute download needs a free USGS API key (environment variable `API_USGS_PAT`). Without one,
the API limits requests and the step takes several hours. The LSTM step takes about 40 minutes on a
laptop GPU (RTX 4070).

The maps in `cq_controls.py` need the US state outlines from the Census Bureau (190 KB). No script
downloads this file, so fetch it once before that step (in PowerShell, use `curl.exe`):

```
mkdir data/raw/boundaries
curl -o data/raw/boundaries/cb_2023_us_state_20m.zip https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip
```

## Repository layout

```
configs/      data and model settings
src/river_nitrate/
              data access, cleaning, C-Q analysis, WRTDS, features, LSTM, loads, metrics
scripts/      one entry point per step
results/      tables and figures (tracked)
dashboard/    Streamlit app and its data bundle
tests/        unit tests (run in CI on every push)
docs/         study design
```

## Data sources

USGS Water Data API (sensor nitrate, parameter 99133, and discharge); USGS NLDI (basin boundaries);
EPA StreamCat (basin attributes); gridMET (daily weather; Abatzoglou, 2013); US Census cartographic
boundaries (state outlines for maps).

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The data sources keep their own terms.
