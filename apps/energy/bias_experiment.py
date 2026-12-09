"""Compare Ontario demand bias corrections on matched 08:00 fixed EST windows."""

import argparse
from datetime import date
import json
from pathlib import Path
import time

import numpy as np

from demand_experiment import fit_boosted, fit_spline, read_forecasts, timestamp
from ieso import HOUR, assumed_available_at, digest, iso, load_reports, parse_origin, provenance, write_json
from recent_benchmark import (CALIBRATION_START, SCORE_END, SCORE_START, TRAIN_2024, TRAIN_2026,
                              blocks, operator_values, paired_interval, point_scores, with_weather)
from boosted_demand import origin_at, version


HISTORY = 28
FRESH_WINDOWS = 70
FRESH_START = date(2026, 11, 20)


def rolling_correction(origins, actual, forecast, available):
    """Subtract forecast-minus-actual median from the last 28 released errors per lead."""
    error = forecast - actual
    corrected = np.full_like(error, np.nan, dtype=float)
    for index, origin in enumerate(origins):
        for hour in range(24):
            eligible = [i for i in range(index) if available[i][hour] <= origin]
            if len(eligible) >= HISTORY:
                corrected[index, hour] = max(0, forecast[index, hour] -
                                             np.median(error[eligible[-HISTORY:], hour]))
    return corrected


def scores(actual, predicted):
    result = point_scores(actual, predicted)
    hourly = predicted - actual
    peak = predicted.max(axis=1) - actual.max(axis=1)
    timing = predicted.argmax(axis=1) - actual.argmax(axis=1)
    return {**result, "peak_bias_mw": float(peak.mean()), "peak_hour_bias": float(timing.mean()),
            "hours_over_1000_mw": int((np.abs(hourly) > 1000).sum()),
            "windows_with_hour_over_1000_mw": int((np.abs(hourly) > 1000).any(axis=1).sum()),
            "peaks_over_1000_mw": int((np.abs(peak) > 1000).sum())}


def development(demand_2024, demand_2026, weather_path, operator_path, known_gaps):
    began = time.perf_counter()
    columns, weather, weather_input = read_forecasts(weather_path)
    history, historical_inputs = load_reports([demand_2024])
    recent, recent_inputs = load_reports([demand_2026])
    early = blocks(history, *TRAIN_2024, weather, purge=True, known_gaps=known_gaps)
    later = blocks(recent, *TRAIN_2026, weather, purge=True, known_gaps=known_gaps)
    rows, actual, origins, temperatures, _, omitted = blocks(
        recent, CALIBRATION_START, SCORE_END, weather, purge=False, known_gaps=known_gaps)
    score = np.array([origin >= origin_at(SCORE_START) for origin in origins])
    train, loads, train_temp = (np.concatenate((early[i], later[i])) for i in (0, 1, 3))
    train_temp, temperatures = train_temp[..., :1], temperatures[..., :1]
    features, names = with_weather(rows, temperatures, columns[:1])

    def blend(fit_rows, fit_loads, fit_temp, mask):
        fit_features, _ = with_weather(fit_rows, fit_temp, columns[:1])
        boosted, model = fit_boosted(fit_features, fit_loads, features[mask], names)
        spline = fit_spline(fit_rows, fit_loads, rows[mask], fit_temp, temperatures[mask])
        return (boosted + spline) / 2, model["model_sha256"]

    fixed, fixed_hash = blend(train, loads, train_temp, np.ones(len(origins), dtype=bool))
    available = [[assumed_available_at(origin + hour * HOUR) for hour in range(24)] for origin in origins]
    corrected = rolling_correction(origins, actual, fixed, available)
    monthly = np.full_like(fixed, np.nan)
    refits = {}
    months = {origin.date().replace(day=1) for origin, include in zip(origins, score) if include}
    for month in sorted(months):
        cutoff = origin_at(month)
        eligible = np.array([row[-1] <= cutoff for row in available])
        mask = score & np.array([origin.date().replace(day=1) == month for origin in origins])
        monthly[mask], model_hash = blend(
            np.concatenate((train, rows[eligible])), np.concatenate((loads, actual[eligible])),
            np.concatenate((train_temp, temperatures[eligible])), mask)
        refits[iso(cutoff)] = {"training_windows": len(loads) + int(eligible.sum()),
                               "boosted_model_sha256": model_hash}

    scored_origins = [origin for origin, include in zip(origins, score) if include]
    forecasts = {"fixed_toronto": fixed[score], "rolling_toronto": corrected[score],
                 "monthly_toronto": monthly[score]}
    if any(not np.isfinite(values).all() or (values < 0).any() for values in forecasts.values()):
        raise ValueError("every scoring origin needs a valid forecast and 28 released residuals per hour")
    y = actual[score]
    operator, matched, evidence = operator_values(operator_path, scored_origins)
    matched_metrics = {name: scores(y[matched], values[matched])
                       for name, values in forecasts.items()} if matched.any() else {}
    if matched.any():
        matched_metrics["ieso"] = scores(y[matched], operator)
    metadata = provenance()
    for name in ("bias_experiment.py", "recent_benchmark.py", "demand_experiment.py", "boosted_demand.py"):
        metadata["source_hashes"][f"apps/energy/{name}"] = digest(Path(__file__).with_name(name).read_bytes())
    metadata["dependencies"] = {name: version(name) for name in ("numpy", "scipy", "lightgbm", "python-dateutil")}
    return {**metadata, "runtime_seconds": time.perf_counter() - began, "period": "2026 development",
            "windows": len(y), "demand_inputs": historical_inputs + recent_inputs, "weather": weather_input,
            "omitted_weather": {"training_2024": early[5], "training_2026": later[5], "replay": omitted},
            "operator_sha256": evidence["sha256"], "fixed_training_windows": len(loads),
            "fixed_boosted_model_sha256": fixed_hash, "monthly_refits": refits,
            "metrics": {name: scores(y, values) for name, values in forecasts.items()},
            "paired_vs_fixed": {name: paired_interval(y, forecasts["fixed_toronto"], forecasts[name])
                                for name in ("rolling_toronto", "monthly_toronto")},
            "fall_matched_metrics": matched_metrics, "origins": list(map(iso, scored_origins)),
            "operator_origins": [iso(origin) for origin, yes in zip(scored_origins, matched) if yes],
            "operator_mw": operator.tolist(), "actual_mw": y.tolist(),
            "forecast_mw": {name: values.tolist() for name, values in forecasts.items()}}


def fresh(path):
    raw = path.read_bytes()
    rows = json.loads(raw)["matched"]
    origins = [parse_origin(row["origin_utc"]) for row in rows]
    if origins != sorted(set(origins)) or any(
            origin != origin_at(origin.date()) or origin.date() < FRESH_START for origin in origins):
        raise ValueError("fresh origins must be unique, chronological and at or after November 20, 2026")
    if not rows:
        return {"matched_windows": 0, "eligible_windows": 0, "required_windows": FRESH_WINDOWS}
    actual, forecast = (np.asarray([row[key] for row in rows], dtype=float)
                        for key in ("actual_mw", "ieso_mw"))
    if (actual.shape != (len(rows), 24) or forecast.shape != actual.shape or
            any(not np.isfinite(array).all() or (array < 0).any() for array in (actual, forecast))):
        raise ValueError("expected 24 finite nonnegative actuals and forecasts per origin")
    available = [[timestamp(value) for value in row["actual_available_at_utc"]] for row in rows]
    if any(len(release) != 24 or any(value < assumed_available_at(origin + hour * HOUR)
                                    for hour, value in enumerate(release))
           for origin, release in zip(origins, available)):
        raise ValueError("actuals are dated before the demand cutoff")
    corrected = rolling_correction(origins, actual, forecast, available)
    eligible = np.flatnonzero(np.isfinite(corrected).all(axis=1))
    result = {"dataset_sha256": digest(raw), "matched_windows": len(rows),
              "eligible_windows": len(eligible), "required_windows": FRESH_WINDOWS}
    if len(eligible) >= FRESH_WINDOWS:
        index = eligible[:FRESH_WINDOWS]
        y, raw_ieso, adjusted = (values[index] for values in (actual, forecast, corrected))
        halves = [{"ieso": scores(y[part], raw_ieso[part]),
                   "corrected_ieso": scores(y[part], adjusted[part])}
                  for part in (slice(0, 35), slice(35, 70))]
        interval = paired_interval(y, raw_ieso, adjusted)
        result.update(origins=[iso(origins[i]) for i in index],
                      metrics={"ieso": scores(y, raw_ieso), "corrected_ieso": scores(y, adjusted)},
                      paired_vs_ieso=interval, halves=halves,
                      meets_hourly_improvement_rule=interval["hourly_reduction_mw"][0] > 0 and all(
                          half["corrected_ieso"]["hourly_mae_mw"] < half["ieso"]["hourly_mae_mw"]
                          for half in halves))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    dev = modes.add_parser("development")
    for flag in ("demand-2024", "demand-2026", "weather", "operator"):
        dev.add_argument(f"--{flag}", required=True, type=Path)
    dev.add_argument("--known-weather-gap", type=date.fromisoformat, action="append", default=[])
    prospective = modes.add_parser("fresh")
    prospective.add_argument("--dataset", required=True, type=Path)
    for mode in (dev, prospective):
        mode.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; choose a new path")
    if args.mode == "development":
        result = development(args.demand_2024, args.demand_2026, args.weather, args.operator,
                             set(args.known_weather_gap))
        summary = {key: result[key] for key in ("windows", "metrics", "paired_vs_fixed", "fall_matched_metrics")}
    else:
        result = summary = fresh(args.dataset)
    write_json(args.output, result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
