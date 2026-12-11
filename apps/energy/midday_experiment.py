"""Replay a forecast-temperature correction on the matched Toronto development windows."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from bias_experiment import HISTORY, scores
from boosted_demand import origin_at, version
from demand_experiment import TORONTO, forecast_window, read_forecasts
from ieso import HOUR, assumed_available_at, digest, parse_origin, write_json
from recent_benchmark import SCORE_END, SCORE_START, paired_interval


MIDDAY = slice(2, 8)  # Hour starts from 10:00 through 15:00 fixed EST.
COOLING_BASE_C = 18
RIDGE_PENALTY = 0.1


def adjust_midday(origins, actual, baseline, temperatures):
    midday_temperature = temperatures[:, MIDDAY]
    features = np.stack((np.maximum(midday_temperature - COOLING_BASE_C, 0),
                         midday_temperature - temperatures[:, :1]), axis=-1)
    residual = actual[:, MIDDAY] - baseline[:, MIDDAY]
    ready = [assumed_available_at(origin + (MIDDAY.stop - 1) * HOUR) for origin in origins]
    result = baseline.copy()
    fits = {}
    for index, origin in enumerate(origins):
        eligible = np.array([release <= origin for release in ready[:index]], dtype=bool)
        if eligible.sum() < HISTORY:
            continue
        train = features[:index][eligible].reshape(-1, features.shape[-1])
        labels = residual[:index][eligible].ravel()
        center, scale = train.mean(axis=0), train.std(axis=0)
        scale[scale == 0] = 1
        lower, upper = train.min(axis=0), train.max(axis=0)
        design = (train - center) / scale
        weights = np.linalg.solve(design.T @ design + len(train) * RIDGE_PENALTY * np.eye(len(center)),
                                  design.T @ labels)
        current = (np.clip(features[index], lower, upper) - center) / scale
        result[index, MIDDAY] = np.maximum(baseline[index, MIDDAY] + current @ weights, 0)
        fits[origin.isoformat()] = {"training_windows": int(eligible.sum()), "center": center.tolist(),
                                    "scale": scale.tolist(), "lower": lower.tolist(),
                                    "upper": upper.tolist(), "weights": weights.tolist()}
    return result, fits


def compare(actual, baseline, challenger):
    results = {}
    for name, forecast in (("rolling_toronto", baseline), ("temperature_adjusted", challenger)):
        midday_error = forecast[:, MIDDAY] - actual[:, MIDDAY]
        results[name] = {**scores(actual, forecast), "midday_mae_mw": float(np.abs(midday_error).mean()),
                         "midday_bias_mw": float(midday_error.mean()),
                         "midday_misses_over_1000_mw": int((np.abs(midday_error) > 1000).sum())}
    return results


def evaluate(bias_path, weather_path):
    began = perf_counter()
    raw = bias_path.read_bytes()
    bias = json.loads(raw)
    keys = bias["origins"]
    origins = [parse_origin(key) for key in keys]
    if origins != sorted(set(origins)) or not origins or any(
            origin != origin_at(origin.date()) or not SCORE_START <= origin.date() < SCORE_END for origin in origins):
        raise ValueError("expected unique chronological development origins at 08:00 fixed EST")
    actual, baseline = (np.asarray(values, dtype=float)
                        for values in (bias["actual_mw"], bias["forecast_mw"]["rolling_toronto"]))
    if any(values.shape != (len(origins), 24) or not np.isfinite(values).all() or (values < 0).any()
           for values in (actual, baseline)):
        raise ValueError("expected 24 finite nonnegative actuals and forecasts per origin")
    columns, weather, weather_input = read_forecasts(weather_path)
    if weather_input["sha256"] != bias["weather"]["sha256"]:
        raise ValueError("expected the same weather vintages as the rolling Toronto replay")
    temperatures = np.array([forecast_window(weather, origin)[0][:, columns.index(TORONTO)] for origin in origins])
    challenger, fits = adjust_midday(origins, actual, baseline, temperatures)
    applied = np.array([origin.isoformat() in fits for origin in origins])
    if not applied.any():
        raise ValueError("insufficient released residuals to score the adjustment")
    groups = {"all": np.ones(len(origins), dtype=bool), "after_warmup": applied,
              "matched_fall": np.isin(keys, bias["operator_origins"]),
              "forecast_hot": temperatures.max(axis=1) >= 28}
    metrics = {name: compare(actual[mask], baseline[mask], challenger[mask])
               for name, mask in groups.items() if mask.any()}
    interval = paired_interval(actual, baseline, challenger)
    control, adjusted = metrics["all"].values()
    advances = (interval is not None and interval["hourly_reduction_mw"][0] > 0 and
                adjusted["midday_misses_over_1000_mw"] < control["midday_misses_over_1000_mw"] and
                adjusted["peak_mae_mw"] <= control["peak_mae_mw"] and
                adjusted["peak_hour_mae"] <= control["peak_hour_mae"])
    return {"runtime_seconds": perf_counter() - began, "period": "2026 development",
            "bias_artifact_sha256": digest(raw), "bias_source_revision": bias["source_revision"],
            "experiment_sha256": digest(Path(__file__).read_bytes()), "weather": weather_input,
            "numpy": version("numpy"), "warmup_windows": HISTORY, "ridge_penalty": RIDGE_PENALTY,
            "cooling_base_c": COOLING_BASE_C, "origins": keys, "fits": fits, "metrics": metrics,
            "paired_vs_rolling": interval, "advances_to_fresh_evaluation": advances,
            "adjusted_mw": challenger.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("bias-result", "weather", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output exists; choose a new path")
    result = evaluate(args.bias_result, args.weather)
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in
                      ("metrics", "paired_vs_rolling", "advances_to_fresh_evaluation")}, indent=2))


if __name__ == "__main__":
    main()
