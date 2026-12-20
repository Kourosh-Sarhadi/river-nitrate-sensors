# River nitrate from high-frequency sensors

Work in progress. Daily and 15-minute nitrate records from 52 USGS sensor sites, mostly in the
US Midwest and Florida, are used to study how nitrate responds to storms and seasons, to compare
WRTDS, XGBoost and a regional LSTM for predicting it, and to measure the error of annual loads
estimated from monthly samples.

See [docs/STUDY_DESIGN.md](docs/STUDY_DESIGN.md) for the questions, data, methods and evaluation.

## First results: concentration-discharge behaviour (question 1)

7,752 storm events at 39 rivers, separated from 15-minute discharge and nitrate records
(`scripts/analyze_cq.py`). Thirteen sites are left out of the event analysis: nine with
discharge driven by tides, pumps, gates or locks, and four with too few events (spring-fed rivers
with steady flow, and one site with too little overlapping data).

![Hysteresis and flushing indices](results/figures/cq_hysteresis_flushing.png)

- In 22 of the 25 Midwest rivers of the modelling set, nitrate peaks after discharge
  (anticlockwise loops, median HI below 0). This fits delayed delivery through tile drains and
  shallow groundwater, not wash-off near the channel. About half of them (12) also flush nitrate
  during storms (median FI above 0.1). Most of the rest are close to chemostatic within events.
- The smaller agricultural streams in Maryland and Pennsylvania behave the other way: storm water
  dilutes their high, groundwater-fed nitrate (Chesterville Branch: FI -0.88).
- Over the whole record, the slope of log C against log Q rises with the share of tile-drained
  land in the basin (Spearman ρ = 0.55, p < 0.001, 41 rivers):

![C-Q slope and tile drainage](results/figures/cq_slope_drainage.png)

![Example events](results/figures/cq_example_events.png)

## Workflow

```
python scripts/select_sites.py          # USGS nitrate sites and daily records
python scripts/download_basins.py       # basin boundaries (NLDI) and attributes (StreamCat)
python scripts/download_gridmet.py      # basin-averaged daily weather
python scripts/download_continuous.py   # 15-minute nitrate and discharge (~1.7 GB transfer)
python scripts/clean_continuous.py      # despiking, sensor flags, regular time grid
python scripts/analyze_cq.py            # C-Q slopes, storm events, hysteresis and flushing
python scripts/plot_cq.py               # figures above
```

A free USGS API key (environment variable `API_USGS_PAT`) is needed in practice for the
15-minute download: without it the API limits requests and the step takes several hours.

## Repository layout

```
configs/      site selection and experiment settings
src/river_nitrate/
              data access, C-Q analysis, models, load estimation
scripts/      one entry point per step
results/      tables and figures (tracked)
tests/        unit tests (run in CI on every push)
docs/         study design and workflow
```

## License

Code is released under the MIT License (see [LICENSE](LICENSE)). The data sources keep their own terms.
