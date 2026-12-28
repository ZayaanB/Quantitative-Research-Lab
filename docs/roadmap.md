# Research status and next steps

## Current evidence

Stock validation has not established a useful edge over latest-price, always-up
or historical-frequency baselines. Pooled training and the CNN lost to the
relevant baselines; probability calibration improved Brier scores without
establishing better directional predictions. See the
[model guides](models.md) and linked validation tables.

Stock 2018–2023 is inspected validation. Downloaded rows from 2024 onward are
only candidate final data; check prior use before freezing. The original stock
final exports/procedure remain missing. See the [final workflow](final-forecast.md).

Energy uses fixed 2018–2021 models, a 2022 range correction and inspected
2023 validation. The approved 2024-only final comparison reused saved artifacts:
MAE improved against the daily baseline, with calibrated coverage near its
90% target. **2024 is consumed.** The 2025 source lacks May 1 HE1 and remains
unscored. See the [results and assumptions](../apps/energy/README.md#final-evaluation).

## Next experiments

Predeclare each procedure and reserve fresh final data.

On 128 inspected 2026 windows, the 28-day Toronto correction had 496 MW
hourly MAE, ahead of the monthly refit (517 MW) and fixed blend (563 MW).
IESO led on the 44 matched fall windows and remains the operating reference.
A midday temperature adjustment showed an uncertain overall gain and worsened
fall MAE. Four-city temperature reached 460 MW and adding forecast dew point
reduced it to 428 MW. Reserve a separate fresh comparison before adopting
dew point. [Four-city forecast dew point](../apps/energy/README.md#four-city-forecast-dew-point)
[Ontario benchmark](../apps/energy/README.md#current-benchmark)

1. Accumulate 08:00 fixed EST IESO snapshots and demand vintages.
   Score the frozen correction after 70 eligible fresh windows.
   [Fresh IESO trial](../apps/energy/README.md#fresh-ieso-trial)
2. Compare IFS and GFS Toronto weather inputs on the frozen 70-window
   holdout. Pearson observations helped in the retrospective replay,
   particularly on large summer misses. Evaluate weather inputs over both
   cold and hot conditions before an operating change.
   [Fresh weather-input trial](../apps/energy/README.md#fresh-weather-input-trial)
3. Evaluate the 28 °C weather switch and the all-days four-city blend on the
   reserved 2027 summer windows. Both lowered development-period hourly MAE.
   Commission the shared input collector on an always-on host.
   [Four-city weather on hot windows](../apps/energy/README.md#four-city-weather-on-hot-windows)
4. Validate the separate peak-hour model on fresh hot days under its frozen
   timing criterion. Compare adaptive ranges separately using coverage,
   width and interval score.
   [Separate peak-hour forecast](../apps/energy/README.md#separate-peak-hour-forecast)

Rationale: [energy research priorities](forecast-model-research.md#energy-research-priorities).

After a benchmark or large test, replace the relevant result table and environment
details; revise this status when conclusions or blockers change. Keep raw artifacts
separate and avoid appending dated progress entries.
