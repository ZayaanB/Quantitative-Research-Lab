# Ontario demand forecasting

Retrospective 24-hour forecasts of Ontario electricity demand in MW. For current
results see the [weather benchmark](#current-benchmark) and its
[reproducibility record](../../results/README.md#ontario-electricity-demand).

## Quick start

Run from the repository root. The importer and seasonal baselines use the
standard library and the OS time-zone database.

```bash
python3 apps/energy/ieso.py --year 2023 \
  --output Notes-dont-commit/energy/ieso-2023
python3 apps/energy/baselines.py backtest \
  --csv Notes-dont-commit/energy/ieso-2023/PUB_Demand_2023.csv \
  --start 2023-01-08 --end 2023-12-31 --retrospective \
  --output Notes-dont-commit/energy/baselines-2023.json
```

For the LightGBM and additive models, install the energy dependencies in `.venv`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r apps/energy/requirements.txt
```

| Script | Purpose |
| --- | --- |
| `baselines.py forecast` | Historical daily and weekly forecasts at one origin |
| `boosted_demand.py` | Calendar and lagged-demand LightGBM validation |
| `uncertainty.py` | Hourly 5th and 95th quantiles with a widening correction fitted on 2022 |
| `demand_experiment.py` | Matched calendar, weather and additive development comparisons |
| `recent_benchmark.py` | 2026 archived-weather and IESO operator benchmark |
| `bias_experiment.py` | Matched Toronto bias experiment and frozen fresh IESO trial |
| `dew_point_experiment.py` | Four-city forecast dew point development comparison |
| `capture_ieso.py` | Archive IESO vintages and grow the fresh matched dataset |

Run a script with `--help` for its arguments. The original LightGBM and quantile
validation use annual IESO CSVs from 2018 through 2023 in chronological order.
Use new output paths. See the [test guide](../../tests/README.md) for native checks.

## Time and availability

IESO uses [fixed EST (UTC−5)](https://ieso.ca/-/media/Files/IESO/Document-Library/engage/ca/ca-Introduction-to-the-Capacity-Auction.pdf).
Hour ending 1 runs from midnight to 01:00. Each origin is 08:00 fixed EST
and each forecast covers the next 24 hours. The peak is the maximum within
that window. Inputs use `Ontario Demand` and require contiguous hourly rows.
The baselines repeat 24- or 168-hour lags, going back another full period when
the most recent lag is unavailable. Calendar features use Toronto local time.

The [annual IESO reports](https://reports-public.ieso.ca/public/Demand/) contain
revised history. The backtests assume each market day's load becomes available
at 08:00 fixed EST the following day. `--retrospective` acknowledges the resulting
limit on operational claims. Downloads retain raw bytes and source metadata
under `Notes-dont-commit/`. See the [IESO terms](https://www.ieso.ca/Terms-of-Use)
before reuse or redistribution. This information is subject to the Terms of Use
set out in the IESO's website (www.ieso.ca).

## Current benchmark

IESO remains the operating reference. The July 15–November 19, 2026
development comparison scored 128 shared windows (3,072 hours). Rolling
correction subtracts the median of the latest 28 available fixed-model errors
at each target hour. The expanding monthly refit keeps the same Toronto
LightGBM and additive blend and adds fully released training windows at 08:00
fixed EST on the first of each month.

| Model | Hourly MAE (MW) | Hourly bias (MW) | Peak MAE (MW) | Peak bias (MW) | Peak timing MAE (h) | Hourly misses | Peak misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed Toronto | 563 | −321 | 628 | −440 | 0.98 | 481 | 23 |
| Rolling Toronto | 496 | +33 | 517 | +19 | 0.98 | 378 | 17 |
| Monthly Toronto | 517 | −248 | 567 | −347 | 0.99 | 392 | 16 |

Misses count absolute errors strictly above 1,000 MW. Bias is forecast minus
actual. Peak timing uses the earliest hour in a tie. Rolling reduced hourly
MAE by 68 MW (paired 95% interval 7–118 MW), and monthly refitting reduced it
by 47 MW (29–69 MW).

On the 44 shared IESO windows (October 7–November 19, 1,056 hours):

| Model | Hourly MAE (MW) | Hourly bias (MW) | Peak MAE (MW) | Peak bias (MW) | Peak timing MAE (h) | Hourly misses | Peak misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IESO | 242 | +70 | 210 | +56 | 1.14 | 3 | 0 |
| Fixed Toronto | 473 | −371 | 522 | −514 | 1.70 | 100 | 4 |
| Rolling Toronto | 350 | −53 | 289 | −103 | 1.52 | 46 | 0 |
| Monthly Toronto | 429 | −299 | 451 | −431 | 1.70 | 73 | 0 |

### Reproduce the benchmark

From the root, use the saved demand snapshots and normalized forecast inputs:

```bash
energy=Notes-dont-commit/energy
run="$energy/benchmark-2026-11-22"
.venv/bin/python apps/energy/bias_experiment.py development \
  --demand-2024 "$energy/ieso-2024-20261109/PUB_Demand_2024.csv" \
  --demand-2026 "$run/PUB_Demand_2026.csv" \
  --weather "$run/weather.csv" --operator "$run/operator.json" \
  --output /tmp/ontario-bias-development.json
```

Use `recent_benchmark.py` with the same input flags to reproduce the
calendar and weather comparisons (654 MW calendar, 563 MW Toronto, 564 MW
four-city). Add `--tune` with a new output path to reproduce the 568 MW
tuned four-city result. Four cities helped on the 19 forecast-hot windows
(753 vs. 794 MW hourly MAE). The sample had zero forecast-cold windows.
Toronto's nominal 90% peak interval covered 94.5% of windows with a mean
width of 2,556 MW.

### Midday temperature adjustment

On the same 128 development windows, the adjustment moved hourly MAE from
495.6 to 491.2 MW (paired 95% interval for improvement −3.1 to +12.2 MW).
Midday MAE fell from 603 to 585 MW, and midday misses above 1,000 MW went from
144 to 136. Peak MAE was 517 vs. 516 MW, and peak timing stayed at 0.98 hours.
On the 44 matched fall windows, hourly MAE rose from 350 to 353 MW and midday
misses rose from 38 to 43. The adjustment did not qualify for fresh evaluation.

The adjustment fits prior released rolling-model residuals using forecast
cooling degrees above 18 °C and warming since 08:00 fixed EST. It modifies the
six hours starting from 10:00 through 15:00 fixed EST and uses the rolling
blend for the first 28 windows while residuals accumulate.

```bash
energy=Notes-dont-commit/energy
.venv/bin/python apps/energy/midday_experiment.py \
  --bias-result "$energy/bias-development-2026-11-23.json" \
  --weather "$energy/benchmark-2026-11-22/weather.csv" \
  --output /tmp/ontario-midday-development.json
```

### Four-city weather on hot windows

At a Toronto forecast maximum of 28 °C or higher, switch from the rolling
Toronto blend to the rolling four-city blend for the 24-hour window. Each
blend uses its own last 28 released errors per target hour in the same
rolling correction.

On 19 forecast-hot development windows, the switch took hourly MAE from
791 to 692 MW and hourly misses above 1,000 MW from 133 to 98. Peak timing
MAE rose from 0.84 to 1.16 hours. Across all 128 windows, hourly MAE was
496 MW for Toronto, 481 MW for the switch and 460 MW for four cities daily.

The frozen comparison reserves June 15–September 15, 2027, with warm-up
beginning May 15. Both blends use the pre-cutoff 00 UTC IFS forecasts and
their original fitted models. Keep all calendar windows and require at
least 19 forecast-hot windows. Check whether the paired 95% interval for
overall hourly MAE reduction is above zero and whether large hourly misses
fall on hot windows. Report peak timing and size errors. The all-days
four-city blend is a separate comparator.

```bash
energy=Notes-dont-commit/energy
.venv/bin/python apps/energy/hot_weather_experiment.py \
  --energy "$energy" --output /tmp/ontario-hot-weather-development.json
```

The holdout uses `--reservation apps/energy/hot-weather-holdout-2027.json`
with `--fresh-weather` and `--fresh-demand` after September 17 at 08:00
fixed EST. Supply demand from May 1 at 08:00 through September 16 at 07:00
fixed EST, including lag history and the final targets. Development input
hashes and exact dependency versions are in the reservation. The original
development files live in the local research archive.

Keep provider evidence for weather publication by the cutoff. The runner
checks the IFS URL, run timestamp, and declared availability in the
normalized CSV. Independently verify the publication evidence before
making an operational claim. Demand release times are assumed when replaying
annual reports, which can contain revisions.

### Four-city forecast dew point

Add hourly forecast dew point for Toronto Pearson, Ottawa, London and Thunder
Bay to the existing temperature inputs. Both models use the same 426 training
windows, 50/50 LightGBM and additive blend, and separate 28-error rolling
corrections. The 128 development windows include 19 with a Toronto forecast
maximum of at least 28 °C. The hot-day selection uses the original temperatures.

| Model | Hourly MAE (MW) | WAPE | Bias (MW) | Peak MAE (MW) | Timing MAE (h) | Hours above 1,000 MW error | Hot MAE (MW) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four-city temperature | 459.85 | 2.79% | +0.48 | 481.26 | 0.98 | 304 | 692.49 |
| Temperature and dew point | 428.42 | 2.60% | +33.23 | 460.47 | 0.86 | 257 | 599.22 |

Hourly MAE fell by 6.83% (paired 95% reduction interval 8–56 MW) and
improved in both halves. Hot-day misses fell from 98 to 84. The peak-size
interval spans zero. The downloaded temperatures differed from the saved
values, so a second comparison used the refreshed temperatures for both
models. Hourly MAE fell from 456.28 to 425.53 MW in that comparison.
These inspected dates support a separate fresh test. IESO remains the
operating reference.

```bash
energy=Notes-dont-commit/energy
.venv/bin/python apps/energy/dew_point_experiment.py \
  --energy "$energy" --runs "$energy/archive/dew-point-development-2026-12-28/runs" \
  --output /tmp/ontario-dew-point.json
```

Use `--download` to fetch missing runs from Open-Meteo. The comparison checks
the original run, site, units and target hours. Publication by 08:00 fixed EST
is assumed retrospectively. Use the saved runs to reproduce the exact scores.

#### 2028 dew-point holdout

The [reservation](dew-point-holdout-2028.json) freezes the original 426
training windows, both model fits and the evaluation rules. Warm up the
rolling corrections from May 15 through June 14, 2028. Score all 93 daily
windows from June 15 through September 15. A hot window has a Toronto forecast
maximum of at least 28 °C. Fewer than 19 hot windows gives an inconclusive result.

Require at least 3% lower hourly MAE, a positive lower paired 95% bound on
the reduction, improvement in both chronological halves and no increase in
hourly misses above 1,000 MW overall or on hot windows. Review bias, peak
size and timing before adoption. IESO remains the operating reference.

Use a separate archive. Run capture daily at 12:40 UTC from May 15 through
September 17, 2028, on a host with a synchronized clock. Both weather fields
come from the same 00 UTC IFS response. The last two captures supply demand
only. Missing or late receipts invalidate the comparison. After September 17
at 08:00 fixed EST, run score once to write `result.json`.

```bash
energy=Notes-dont-commit/energy
archive="$energy/dew-point-fresh-2028"
.venv/bin/python apps/energy/dew_point_holdout.py capture --energy "$energy" --archive "$archive"
.venv/bin/python apps/energy/dew_point_holdout.py score --energy "$energy" --archive "$archive"
```

### Separate peak-hour forecast

The peak-hour model estimates timing separately from the hourly MW forecast.
It uses the original four-city weather and demand-history features, fits a
binary peak classifier on 426 original training windows, and chooses the
median hour of the within-window peak scores.

On the same 19 forecast-hot development windows, peak timing MAE was
1.16 hours for the four-city maximum, 0.84 for the Toronto maximum, and
0.58 for the separate model. The separate model was within one hour on 18
windows, with one miss beyond two hours. The four-city hourly forecasts
are used as published by the demand experiment.

A separate reservation uses the same June 15–September 15, 2027 dates,
weather evidence and demand history described in the four-city holdout.
It requires at least 19 forecast-hot windows and does not retrain on them.
The timing decision requires positive lower paired 95% bounds against
both forecast maxima and no increase in misses beyond two hours compared
with four cities. The timing comparison has its own result.

```bash
energy=Notes-dont-commit/energy
.venv/bin/python apps/energy/separate_peak_hour.py \
  --energy "$energy" --output /tmp/ontario-peak-hour-development.json
```

For the fresh test, add `--reservation apps/energy/peak-hour-holdout-2027.json`
and pass the same `--fresh-weather` and `--fresh-demand` inputs as for the
four-city holdout after the complete block matures.

### Fresh IESO trial

Capture starts with November 20, 2026 origins. Each run saves the IESO
directory listing, the two latest eligible numbered XML reports per origin,
response timestamps and hashes, and the demand CSV vintage. The collector
requires XML creation and HTTP Last-Modified at or before 13:00 UTC
(08:00 fixed EST). It saves the first captured full demand window after
the demand cutoff and keeps that vintage for scoring.

```bash
archive=Notes-dont-commit/energy/ieso-fresh-2026-11-20
.venv/bin/python apps/energy/capture_ieso.py \
  --archive "$archive" --trial-output "$archive/trial.json"
```

The local `ontario-ieso-capture.timer` runs this command daily at 13:10 UTC
(08:10 fixed EST). Use `systemctl --user list-timers ontario-ieso-capture.timer`
to check its schedule and `journalctl --user -u ontario-ieso-capture.service`
to check recent runs.

The trial replays the same 28-error median against unadjusted IESO using
only matched fresh windows and demand vintages captured by each origin.
It scores the first 70 windows with enough prior residuals. Look for a
positive lower bound on paired hourly MAE improvement and lower hourly
MAE in both chronological 35-window halves. Review peak errors and
misses before any operating change. The capture command saves the trial
once the holdout is complete.

### Fresh weather-input trial

Starting December 11, 2026, compare the Toronto Pearson 00 UTC ECMWF IFS
and NOAA GFS Global runs on the same 24-hour windows. Both use the frozen
Toronto demand blend, the same as-of demand lags and a shared hourly median
correction computed from the final 28 released development residuals per
hour. This freezes the correction for the weather comparison. The demand
models and correction use the original training and development data.

The separate `ontario-weather-input.timer` starts capture at 12:40 UTC
(07:40 fixed EST) on the local host. It needs the host awake and online.
If the timer misses its start, run the collector directly while there is
still time before 13:00 UTC. Save the raw runs and both predictions before
that cutoff.
Require both runs and mature demand vintages for each matched window.
Read the first 70 matched windows once, with no scores during collection.
The paired report records hourly and midday MAE, bias, peak size and timing,
and misses above 1,000 MW. A positive lower bound in the paired 95% hourly
MAE interval establishes the trial's improvement criterion.

```bash
archive=Notes-dont-commit/energy/weather-input-fresh-2026-12-11
.venv/bin/python apps/energy/weather_input_trial.py collect --archive "$archive"
.venv/bin/python apps/energy/weather_input_trial.py score --archive "$archive"
```

### Archived forecast inputs

#### Collect inputs for both summer holdouts

Run `summer_inputs.py` on an always-on host with a synchronized clock,
Python 3.10+, and durable local storage. It saves the four-city 00 UTC IFS
response, the last published Ontario demand CSV, and their download times
and checksums. A capture that crosses 08:00 fixed EST is rejected.

Use the [systemd service](systemd/ontario-summer-inputs.service) and
[timer](systemd/ontario-summer-inputs.timer) under a persistent user manager.
Set `ONTARIO_REPO` and `ONTARIO_ARCHIVE` to absolute paths in
`~/.config/ontario-summer-inputs.env`. Install the two units under
`~/.config/systemd/user/`, then reload and enable the timer.
It runs at 12:40 UTC from May 15 through September 17, 2027. Check the
journal after installation and verify a pre-cutoff receipt before relying
on the schedule.

```bash
systemctl --user daemon-reload
systemctl --user enable --now ontario-summer-inputs.timer
systemctl --user list-timers ontario-summer-inputs.timer
journalctl --user -u ontario-summer-inputs.service
```

Run the capture command before the cutoff for a commissioning check or to
recover a missed timer on that date. After the September 17 capture, export
the inputs for both frozen comparisons.

```bash
archive=/absolute/path/to/summer-input-archive
python3 apps/energy/summer_inputs.py --archive "$archive" capture
python3 apps/energy/summer_inputs.py --archive "$archive" export \
  --start 2027-05-15 --end 2027-09-16 --output /tmp/ontario-summer-inputs
```

The export checks the on-time receipts, fails on missing dates or hours and
uses the first eligible archived value per demand hour. Use its
`weather.csv` and `demand.csv` for both holdouts. Keep the raw archive and
`inputs.json` as evidence. The Toronto IFS-versus-GFS and IESO collectors
have their own schedules and archives.

#### Input formats

The weather CSV uses the header below. Include 24 UTC target-hour starts
from a single forecast issuance per origin. Additional Celsius location
columns end in `_c` and follow `toronto_c`. Preserve the raw forecast and
evidence of when it was available.

```text
origin_utc,target_start_utc,issued_at_utc,available_at_utc,source,toronto_c
```

The recent benchmark uses the archived `operator.json` with issue times,
HTTP Last-Modified timestamps, raw hashes and hourly values. For a
`demand_experiment.py` run, `adequacy_input.py --manifest snapshots.csv
--output operator.csv` converts saved XML to the required CSV. The manifest
header is `origin_date_est,available_at_utc,source,xml`. Provide the source
URL and XML path relative to the manifest, with both delivery dates
represented at each origin. Use Ontario **Average Demand** for the
hourly benchmark. [IESO field definitions](https://reports-public.ieso.ca/docrefs/helpfile/Adequacy3_h2.pdf)

## Final evaluation

**2024 has been consumed.** The frozen retrospective evaluation scored
365 windows (8,760 hours) using models fitted through 2021 and a 2022 range
correction. LightGBM achieved 688.48 MW hourly MAE (4.31% WAPE) against
863.66 MW for the daily baseline. Peak MAE was 731.94 MW and the
calibrated hourly interval covered 91.77%. The 2025 source lacks May 1 hour
ending 1 and remains unscored.

The frozen procedure, result and `.used` marker are preserved in
`Notes-dont-commit/energy/`. Keep the marker with its procedure. Reserve
fresh data for another final comparison. See the [research status](../../docs/roadmap.md)
and [forecast research](../../docs/forecast-model-research.md) for follow-up work.
