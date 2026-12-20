# Study design: river nitrate from high-frequency sensors

Status: design of 2026-12-19, completed 2026-12-20; the choices made during implementation are listed near the end.

## Motivation

Nitrate from farmland is the main cause of the hypoxic "dead zone" in the Gulf of Mexico and a
recurring problem for drinking water in the US Midwest. For decades, nitrate in rivers was measured
in grab samples, typically monthly, and loads were estimated by regression models such as WRTDS
(Hirsch et al., 2010). Since about 2010 the USGS has installed optical nitrate sensors that record
every 15 minutes. These records show how concentration changes during individual storms, which
monthly samples cannot resolve.

This project uses the USGS sensor network to answer three questions:

1. **Process.** How does nitrate respond to storm events and seasons, and which basin
   characteristics explain the differences between rivers?
2. **Prediction.** Can a regional LSTM, trained on all sensor sites together, predict daily nitrate
   better than WRTDS and XGBoost, including at sites it has never seen?
3. **Management.** How large is the error of annual nitrate loads estimated from monthly samples,
   with sensor records taken as the truth, and does a model trained on the sensor network reduce it?

## Data

All data are open and small enough for a slow connection (measured on 2026-12-19).

| Source | Content | Size |
|---|---|---|
| USGS Water Data API, parameter 99133 | Nitrate plus nitrite (mg/L as N), daily means and 15-minute values | ~30 MB daily; 600 site-years at 15 minutes, ~1.7 GB transferred |
| USGS Water Data API, parameter 00060 | Discharge, daily and 15-minute | included above |
| NLDI (USGS) | Basin boundary and NHDPlus COMID for each gauge | a few MB |
| EPA StreamCat | Basin attributes: % cropland, % agricultural (tile) drainage, fertilizer, manure and biological N fixation, baseflow index, clay, water table depth, climate | < 1 MB |
| gridMET | Daily precipitation and Tmax/Tmin averaged over each basin (modelling set only) | ~2.8 GB transferred |

### Sites

The USGS publishes daily sensor nitrate for 187 sites. Requiring at least about 3.5 years of daily
values (median 9 years) and discharge on at least 90% of those days leaves 52 sites
(`scripts/select_sites.py`, `data/processed/sites.csv`), in three groups:

| Group | Sites | Used in |
|---|---|---|
| Rivers up to 25,000 km²: Iowa 10, Illinois 9, Indiana 8, one each in Maryland, Pennsylvania, Kentucky and Florida | 31 | all three questions |
| Large rivers (Mississippi at Clinton and Baton Rouge, Missouri at St. Joseph and Hermann, Ohio, Wabash, White, Kansas, Iowa, Potomac) | 10 | questions 1 and 3 |
| No defined drainage area: ten Florida springs, spring-fed rivers and canals, and the urban Grand Calumet River (Indiana) | 11 | question 1, as a contrast |

Mean nitrate ranges from 0.06 to 10 mg/L (median 2.4). Many Midwest sensors are removed in winter,
so records have seasonal gaps (median completeness 86%).

## Question 1: concentration-discharge behaviour

- **Long-term C-Q relation**: slope b of log C against log Q for each site. b near 0 means
  concentration hardly changes with flow (chemostatic, Godsey et al., 2009); b > 0 means
  concentration rises with flow (mobilisation); b < 0, dilution.
- **Storm events**, from 15-minute data: events are separated from discharge with a baseflow filter
  and a peak threshold. For each event, the hysteresis index (Lloyd et al., 2016) shows whether
  concentration peaks before or after discharge (clockwise loops point to nitrate sources close to
  the stream, anticlockwise to slower subsurface pathways), and the flushing index (Vaughan et al.,
  2017) shows whether the event raises or dilutes concentration.
- **Seasonality**: how b and the event indices change between seasons.
- **Controls**: which StreamCat attributes explain the differences between sites (rank correlation
  and a random forest with SHAP values, interpreted with caution given ~40 sites).

Expected contrast: tile-drained Midwest basins should flush nitrate during events, while
spring-fed Florida rivers should be nearly chemostatic.

## Question 2: predicting daily nitrate

Target: daily mean nitrate at the 31 sites of the modelling set.

| Model | Type | Inputs |
|---|---|---|
| WRTDS | one regression per site, weighted in time, discharge and season | daily Q, date |
| XGBoost | one regional model | lagged and accumulated Q, precipitation and temperature, season, StreamCat attributes |
| LSTM | one regional network (PyTorch) | daily Q, precipitation, Tmax, Tmin, day of year, StreamCat attributes |

WRTDS is implemented in Python here, following Hirsch et al. (2010), since the reference version is an
R package (EGRET); results are checked against published WRTDS behaviour on one site.

Three tests:

1. **Temporal**: fit on the earlier part of each record, test on the last three years.
2. **Gap filling**: hide random blocks of 2-8 weeks inside the record and predict them, as needed for
   continuous load estimates.
3. **Sites without sensors**: spatial cross-validation in which whole sites are held out (WRTDS
   cannot do this without local data; the regional models can).

Metrics: KGE, NSE, percent bias, error of the monthly mean concentration, and skill during events
(top 10% of flows).

## Question 3: load estimates from monthly sampling

Sensor records serve as the reference: daily load = concentration × discharge, summed by year.

- From each sensor record, draw monthly "grab samples" many times (random day within each month),
  fit WRTDS to them as an agency would, and compare the estimated annual loads with the sensor loads.
  This gives the error distribution of the conventional method, site by site.
- Repeat with the regional model of question 2, trained on the other sites and combined with the
  monthly samples of the site.
- Report how the error depends on basin size and flashiness, and how often a monthly design misses
  the large spring storms that carry most of the annual load. The Mississippi at Baton Rouge gives
  the load reaching the Gulf of Mexico.

## Deliverables

- Reproducible pipeline (config files, one script per step, unit tests in CI), as in the rainfall-runoff
  project.
- Figures: C-Q slopes and hysteresis loops on a map, event index distributions by group, model skill
  by test, load error against basin size.
- Streamlit dashboard: pick a site and see its nitrate and discharge record, storm loops and model
  predictions.
- README with the main findings and their limits.

## Choices made during implementation

- **Cleaning** (`cleaning.py`): readings flagged EQUIP are dropped; negative readings down to
  -0.1 mg/L are set to 0 and lower ones dropped; isolated spikes (more than 0.5 mg/L and 20% away
  from the rolling median of 5 readings) are removed; gaps up to one hour are interpolated. This
  removes 0.06% of the 15-minute readings.
- **Storm events** (`cq.py`): a peak needs a prominence of log(1.5) in log discharge, i.e. at least
  1.5 times the higher of the minima on either side, and 24 hours from the previous peak. Events are
  analysed when at least 80% of their hours have both series, at most 20% have estimated (often
  ice-affected) discharge, and each limb has three hours of data. Sites with more than 80 detected
  events per year (tidal springs, pumped canals, rivers below locks and dams, and wastewater-dominated
  urban rivers) are left out of the event analysis, since their flow peaks are not storms.
- **Hysteresis index**: both series are normalised to 0-1 over each event and the index is the mean
  difference between the rising and falling limbs at normalised discharge levels 0.02-0.98
  (Lloyd et al., 2016; Vaughan et al., 2017). The flushing index is the normalised concentration at
  peak discharge minus that at the start of the event (Vaughan et al., 2017).
- **WRTDS** (`wrtds.py`): weighted least squares on uncensored sensor values, fitted at every
  estimation day, without the widening of the time window near the ends of the record that EGRET
  applies. A test checks that it reproduces noise-free data generated by the WRTDS model itself.
- **Test design** (`dataset.py`): the temporal test is the last three years of each record; the year
  before it is the validation period used for early stopping of XGBoost and the LSTM (WRTDS is
  fitted to training and validation years). 15% of the earlier days are hidden in 2-8 week blocks
  for the gap-filling test. The site-held-out test uses five folds of six or seven sites; the
  regional models are trained there on all years of the other sites.
- **Loads** (`loads.py`): reference years have at least 330 days of sensor nitrate and discharge.
  Monthly samples are the daily sensor value of one random day with data in each month, drawn 100
  times per site. Besides WRTDS, simple linear interpolation between samples is included, since
  agencies use it too, and the regional model is combined with the samples by rescaling it with the
  smoothed sample/model ratio (30-day half-window, chosen as the best of 15, 30, 60 and 182 days in a
  check on these data).

## Known limits

- Sites are clustered in the Midwest and Florida, so conclusions describe those settings.
- Provisional data in the most recent year may still change.
- Sensor nitrate is nitrate plus nitrite, which in rivers is almost all nitrate.
- Winter gaps mean annual loads are only computed for years with enough coverage, or after gap filling
  (question 2), which will be stated for each result.

## References

Godsey, S. E., Kirchner, J. W., and Clow, D. W. (2009), Hydrological Processes 23, 1844-1864.
Hirsch, R. M., Moyer, D. L., and Archfield, S. A. (2010), JAWRA 46, 857-880.
Lloyd, C. E. M., Freer, J. E., Johnes, P. J., and Collins, A. L. (2016), Hydrology and Earth System Sciences 20, 625-632.
Vaughan, M. C. H., et al. (2017), Water Resources Research 53, 5345-5363.
Kratzert, F., et al. (2019), Hydrology and Earth System Sciences 23, 5089-5110.
Hill, R. A., et al. (2016), StreamCat, JAWRA 52, 120-128.
Abatzoglou, J. T. (2013), International Journal of Climatology 33, 121-131.
