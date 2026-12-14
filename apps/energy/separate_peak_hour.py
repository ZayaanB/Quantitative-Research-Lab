"""Score independent peak-hour forecasts on the original Ontario hot windows."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from boosted_demand import PARAMETERS, ROUNDS, origin_at, version
from hot_weather_experiment import HOLDOUT_END, HOLDOUT_START, HOT_C, MIN_HOT, SITES, WARMUP
from hot_weather_experiment import evaluate as evaluate_demand_holdout
from hot_weather_experiment import protocol as demand_protocol
from ieso import HOUR, ROOT, UTC, assumed_available_at, digest, iso, load_reports, write_json
from demand_experiment import read_forecasts
from recent_benchmark import SCORE_END, SCORE_START, TRAIN_2024, TRAIN_2026, blocks, with_weather


SUMMER_RESERVATION = ROOT / "apps" / "energy" / "hot-weather-holdout-2027.json"
BASELINES = ("four_city_argmax", "toronto_argmax")


def protocol(energy):
    demand = demand_protocol(energy)
    frozen = json.loads(SUMMER_RESERVATION.read_bytes())
    if any(frozen.get(key) != value for key, value in demand.items()):
        raise ValueError("the existing demand holdout does not match its frozen inputs")
    return {"separate_model_sha256": digest(Path(__file__).read_bytes()),
            "demand_reservation_sha256": digest(SUMMER_RESERVATION.read_bytes()),
            "warmup_start_est": WARMUP.isoformat(), "holdout_start_est": HOLDOUT_START.isoformat(),
            "holdout_end_exclusive_est": HOLDOUT_END.isoformat(), "threshold_c": HOT_C,
            "minimum_hot_windows": MIN_HOT, "dependencies": demand["dependencies"],
            "development_inputs": demand["development_inputs"],
            "timing_rule": "median hour of the within-window normalized binary LightGBM peak scores",
            "criterion": "positive lower paired 95% bounds on hot-window timing MAE reduction against both "
                         "hourly-forecast maxima and no more >2-hour misses than four-city",
            "resampling": {"calendar_block_days": 7, "samples": 2000, "seed": 42}}


def median_hour(weights):
    if (weights.ndim != 2 or weights.shape[1] != 24 or not np.isfinite(weights).all()
            or (weights < 0).any() or (weights.sum(axis=1) <= 0).any()):
        raise ValueError("expected nonnegative weights over the 24 target hours")
    return (weights.cumsum(axis=1) >= weights.sum(axis=1, keepdims=True) / 2).argmax(axis=1)


def predict_peak(features, actual, target_features, names):
    # The earliest maximum is the same peak definition used by the demand benchmark.
    labels = np.zeros_like(actual, dtype=int)
    labels[np.arange(len(actual)), actual.argmax(axis=1)] = 1
    model = lgb.train(PARAMETERS | {"objective": "binary"},
                      lgb.Dataset(features.reshape(-1, len(names)), label=labels.ravel(), feature_name=list(names)),
                      num_boost_round=ROUNDS)
    weights = model.predict(target_features.reshape(-1, len(names)), num_threads=1).reshape(-1, 24)
    return median_hour(weights), weights, model.model_to_string()


def timing_scores(actual, predicted):
    errors = predicted - actual
    absolute = np.abs(errors)
    return {"windows": len(errors), "timing_mae_hours": float(absolute.mean()),
            "timing_bias_hours": float(errors.mean()), "exact": int((absolute == 0).sum()),
            "within_one_hour": int((absolute <= 1).sum()), "misses_over_two_hours": int((absolute > 2).sum())}


def timing_intervals(hot, realized, hours):
    if hot.sum() < MIN_HOT:
        return None
    block_days = 7
    count = len(hot)
    rng = np.random.default_rng(42)
    starts = rng.integers(count, size=(2000, (count + block_days - 1) // block_days))
    indices = ((starts[..., None] + np.arange(block_days)) % count).reshape(2000, -1)[:, :count]
    count_hot = hot[indices].sum(axis=1)
    valid = count_hot > 0
    candidate_error = np.abs(hours["separate_peak_model"] - realized)
    intervals = {}
    for name in BASELINES:
        reduction = np.zeros(count)
        reduction[hot] = np.abs(hours[name] - realized) - candidate_error
        sampled = reduction[indices].sum(axis=1)[valid] / count_hot[valid]
        intervals[name] = np.quantile(sampled, (0.025, 0.975)).tolist()
    return intervals


def evaluate(energy, *, reservation=None, weather_path=None, demand_paths=()):
    benchmark = energy / "benchmark-2026-11-22"
    source = energy / "hot-weather-development-2026-12-12.json"
    design = protocol(energy)
    holdout = reservation is not None
    if holdout:
        frozen = json.loads(reservation.read_bytes())
        if any(frozen.get(key) != value for key, value in design.items()):
            raise ValueError("the peak-hour holdout inputs or design changed")
        if datetime.fromisoformat(frozen["reserved_at_utc"]) >= origin_at(WARMUP):
            raise ValueError("the timing model must be reserved before warm-up")
        reference = evaluate_demand_holdout(energy, reservation=SUMMER_RESERVATION,
                                            weather_path=weather_path, demand_paths=demand_paths)
        reference_hash = digest(reservation.read_bytes())
    else:
        raw = source.read_bytes()
        reference = json.loads(raw)
        reference_hash = digest(raw)
    paths = (energy / "ieso-2024-20261109/PUB_Demand_2024.csv", benchmark / "PUB_Demand_2026.csv",
             benchmark / "weather.csv")
    inputs = {path.name: digest(path.read_bytes()) for path in paths}
    if reference["period"] != ("2027 holdout" if holdout else "2026 development") or any(
            reference["protocol"]["development_inputs"].get(name) != value for name, value in inputs.items()):
        raise ValueError("the peak model must use the original demand and weather snapshots")
    columns, weather, _ = read_forecasts(paths[2])
    if columns != SITES:
        raise ValueError("expected the original four weather sites")
    old, _ = load_reports([paths[0]])
    recent, _ = load_reports([paths[1]])
    first = blocks(old, *TRAIN_2024, weather, purge=True, known_gaps=set())
    second = blocks(recent, *TRAIN_2026, weather, purge=True, known_gaps=set())
    training_rows, training_actual, training_weather = (
        np.concatenate((first[i], second[i])) for i in (0, 1, 3))
    training_origins = first[2] + second[2]
    latest_label = max(assumed_available_at(origin + 23 * HOUR) for origin in training_origins)
    if latest_label >= origin_at(SCORE_START):
        raise ValueError("training demand overlaps the evaluation")
    if holdout:
        recent, demand_evidence = load_reports(demand_paths)
        _, weather, weather_evidence = read_forecasts(weather_path)
        replay_evidence = reference["holdout_evidence"]
        if (weather_evidence["sha256"] != replay_evidence["weather"]["sha256"] or
                [item["sha256"] for item in demand_evidence] !=
                [item["sha256"] for item in replay_evidence["demand"]]):
            raise ValueError("holdout demand or weather changed during the replay")
        start, end = HOLDOUT_START, HOLDOUT_END
    else:
        start, end = SCORE_START, SCORE_END
    rows, actual, origins, temperatures, _, _ = blocks(recent, start, end, weather, purge=False, known_gaps=set())
    keys = list(map(iso, origins))
    hot = temperatures[..., 0].max(axis=1) >= HOT_C
    hot_keys = [key for key, yes in zip(keys, hot) if yes]
    if keys != reference["origins"] or hot_keys != reference["hot_origins"]:
        raise ValueError("evaluation origins or forecast-hot mask differ from the original comparison")
    np.testing.assert_array_equal(actual, reference["actual_mw"])
    if holdout and not hot.any():
        return {"period": "2027 holdout", "protocol": design, "hot_origins": hot_keys,
                "outcome": "insufficient hot windows", "required_hot_windows": MIN_HOT,
                "reservation_sha256": reference_hash, "holdout_evidence": reference["holdout_evidence"]}
    fit, names = with_weather(training_rows, training_weather, SITES)
    features, _ = with_weather(rows[hot], temperatures[hot], SITES)
    predicted, weights, model = predict_peak(fit, training_actual, features, names)
    realized = actual[hot].argmax(axis=1)
    four_city = np.asarray(reference["forecasts_mw"]["four_city"])[hot]
    toronto = np.asarray(reference["forecasts_mw"]["toronto"])[hot]
    forecast_hours = {"four_city_argmax": four_city.argmax(axis=1), "toronto_argmax": toronto.argmax(axis=1),
                      "separate_peak_model": predicted}
    baseline_errors = np.abs(forecast_hours["four_city_argmax"] - realized)
    candidate_errors = np.abs(predicted - realized)
    prefix = ROOT / "apps" / "energy"
    source_paths = [Path(__file__), *(prefix / name for name in ("boosted_demand.py", "demand_experiment.py",
                                                               "hot_weather_experiment.py", "ieso.py",
                                                               "recent_benchmark.py", "baselines.py"))]
    metrics = {name: timing_scores(realized, values) for name, values in forecast_hours.items()}
    result = {"period": reference["period"], "source_sha256": reference_hash, "protocol": design, "threshold_c": HOT_C,
            "input_sha256": inputs, "code_sha256": {path.name: digest(path.read_bytes()) for path in source_paths},
            "dependencies": {name: version(name) for name in ("numpy", "scipy", "lightgbm", "python-dateutil")},
            "training_windows": len(training_origins), "training_origins": list(map(iso, training_origins)),
            "last_training_label_available_utc": iso(latest_label), "hot_origins": hot_keys,
            "actual_peak_offset_hours": realized.tolist(),
            "forecast_peak_offset_hours": {name: values.tolist() for name, values in forecast_hours.items()},
            "relative_hour_scores": weights.tolist(), "model_text": model,
            "metrics": metrics,
            "vs_four_city_days": {"improved": int((candidate_errors < baseline_errors).sum()),
                                  "same": int((candidate_errors == baseline_errors).sum()),
                                  "worse": int((candidate_errors > baseline_errors).sum())},
            "unchanged_four_city_hourly_mae_mw": reference["metrics"]["hot"]["four_city"]["hourly_mae_mw"]}
    if holdout:
        intervals = timing_intervals(hot, realized, forecast_hours)
        result.update(paired_improvement_hours=intervals, holdout_evidence=reference["holdout_evidence"],
                      required_hot_windows=MIN_HOT)
        if intervals is None:
            result["outcome"] = "insufficient hot windows"
        else:
            improved = (all(bound[0] > 0 for bound in intervals.values()) and
                        metrics["separate_peak_model"]["misses_over_two_hours"] <=
                        metrics["four_city_argmax"]["misses_over_two_hours"])
            result["outcome"] = "improved" if improved else "criterion not met"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reservation", type=Path, help="write during development or read during holdout")
    parser.add_argument("--fresh-weather", type=Path)
    parser.add_argument("--fresh-demand", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists() or (args.reservation and args.output.resolve() == args.reservation.resolve()):
        parser.error("choose a new output path separate from the reservation")
    if args.fresh_weather or args.fresh_demand:
        if not (args.reservation and args.fresh_weather and args.fresh_demand):
            parser.error("holdout needs --reservation, --fresh-weather and --fresh-demand")
        result = evaluate(args.energy, reservation=args.reservation, weather_path=args.fresh_weather,
                          demand_paths=args.fresh_demand)
    else:
        result = evaluate(args.energy)
        if args.reservation:
            now = datetime.now(UTC)
            if now >= origin_at(WARMUP):
                raise ValueError("reserve the timing model before warm-up")
            write_json(args.reservation, {**result["protocol"], "reserved_at_utc": iso(now)})
    write_json(args.output, result)
    keys = ("training_windows", "metrics", "vs_four_city_days", "paired_improvement_hours",
            "outcome", "required_hot_windows")
    print(json.dumps({key: result[key] for key in keys if key in result}, indent=2))


if __name__ == "__main__":
    main()
