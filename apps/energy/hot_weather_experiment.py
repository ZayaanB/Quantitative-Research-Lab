"""Compare a fixed forecast-hot weather switch with the rolling Toronto blend."""

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import numpy as np

from bias_experiment import rolling_correction, scores
from boosted_demand import origin_at, version
from demand_experiment import TORONTO, fit_boosted, fit_spline, read_forecasts
from ieso import HOUR, ROOT, UTC, assumed_available_at, digest, iso, load_reports, write_json
from recent_benchmark import (CALIBRATION_START, SCORE_END, SCORE_START, TRAIN_2024, TRAIN_2026,
                              blocks, paired_interval, with_weather)


HOT_C = 28
SITES = (TORONTO, "ottawa_c", "london_c", "thunder_bay_c")
WARMUP = date(2027, 5, 15)
HOLDOUT_START = date(2027, 6, 15)
HOLDOUT_END = date(2027, 9, 16)
MIN_HOT = 19
DEPENDENCIES = ("numpy", "scipy", "lightgbm", "python-dateutil")


def protocol(energy):
    files = [Path(__file__), *(ROOT / "apps" / "energy" / name for name in
             ("bias_experiment.py", "boosted_demand.py", "demand_experiment.py", "ieso.py",
              "recent_benchmark.py", "baselines.py"))]
    benchmark = energy / "benchmark-2026-11-22"
    training = [energy / "ieso-2024-20261109/PUB_Demand_2024.csv", benchmark / "PUB_Demand_2026.csv",
                benchmark / "weather.csv", benchmark / "default.json", energy / "bias-development-2026-11-23.json"]
    return {"threshold_c": HOT_C, "sites": list(SITES), "warmup_start_est": WARMUP.isoformat(),
            "holdout_start_est": HOLDOUT_START.isoformat(), "holdout_end_exclusive_est": HOLDOUT_END.isoformat(),
            "minimum_hot_windows": MIN_HOT, "source_hashes": {path.name: digest(path.read_bytes()) for path in files},
            "development_inputs": {path.name: digest(path.read_bytes()) for path in training},
            "dependencies": {name: version(name) for name in DEPENDENCIES},
            "criterion": "positive lower paired 95% bound on hourly MAE reduction over the full block "
                         "and fewer >1000 MW hours on forecast-hot windows; report peak metrics"}


def replay(train_blocks, rows, labels, origins, temperatures, reference, scored):
    train, loads, training_weather = (np.concatenate((train_blocks[0][i], train_blocks[1][i]))
                                      for i in (0, 1, 3))
    forecasts, fixed = {}, {}
    available = [[assumed_available_at(origin + hour * HOUR) for hour in range(24)] for origin in origins]
    for key, columns in (("toronto", SITES[:1]), ("four_city", SITES)):
        train_temp = training_weather[..., :len(columns)]
        test_temp = temperatures[..., :len(columns)]
        fit, names = with_weather(train, train_temp, columns)
        features, _ = with_weather(rows, test_temp, columns)
        boosted, model = fit_boosted(fit, loads, features, names)
        if model["model_sha256"] != reference["models"][key]["model_sha256"]:
            raise ValueError(f"{key} fit did not reproduce the original model")
        fixed[key] = (boosted + fit_spline(train, loads, rows, train_temp, test_temp)) / 2
        forecasts[key] = rolling_correction(origins, labels, fixed[key], available)[scored]
    hot = temperatures[scored, :, 0].max(axis=1) >= HOT_C
    forecasts["hot_switch"] = np.where(hot[:, None], forecasts["four_city"], forecasts["toronto"])
    if any(not np.isfinite(values).all() for values in forecasts.values()):
        raise ValueError("every comparison window must have both 28-day corrections")
    return forecasts, {key: values[scored] for key, values in fixed.items()}, hot


def compare(labels, forecasts, hot, fall):
    metrics = {}
    for group, mask in (("all", np.ones(len(hot), dtype=bool)), ("hot", hot),
                        ("other", ~hot), ("matched_fall", fall)):
        if not mask.any():
            continue
        actual = labels[mask]
        metrics[group] = {}
        for key, values in forecasts.items():
            prediction = values[mask]
            midday_error = np.abs((prediction - actual)[:, 2:8])
            metrics[group][key] = {**scores(actual, prediction), "midday_mae_mw": float(midday_error.mean()),
                                   "midday_misses_over_1000_mw": int((midday_error > 1000).sum())}
    return metrics


def validate_holdout_weather(origins):
    for (origin, _), (_, (source, issued, _)) in origins.items():
        cycle = origin.replace(hour=0)
        url = urlsplit(source.split(maxsplit=1)[0])
        query = parse_qs(url.query)
        if (datetime.fromisoformat(issued) != cycle or url.scheme != "https" or
                url.netloc != "single-runs-api.open-meteo.com" or url.path != "/v1/forecast" or
                query.get("models") != ["ecmwf_ifs"] or
                query.get("run") != [cycle.strftime("%Y-%m-%dT%H:%M")]):
            raise ValueError("the holdout requires the original Open-Meteo 00 UTC ECMWF IFS source")


def evaluate(energy, *, reservation=None, weather_path=None, demand_paths=()):
    began = perf_counter()
    benchmark = energy / "benchmark-2026-11-22"
    reference_path = benchmark / "default.json"
    bias_path = energy / "bias-development-2026-11-23.json"
    design = protocol(energy)
    if reservation is not None:
        frozen = json.loads(reservation.read_bytes())
        if any(frozen.get(key) != value for key, value in design.items()):
            raise ValueError("frozen procedure, source or development inputs changed")
        if datetime.fromisoformat(frozen["reserved_at_utc"]) >= origin_at(WARMUP):
            raise ValueError("holdout reservation must precede warm-up")
        last_origin = origin_at(HOLDOUT_END - timedelta(days=1))
        if datetime.now(UTC) < assumed_available_at(last_origin + 23 * HOUR):
            raise ValueError("the last holdout demand window is not mature")
    reference = json.loads(reference_path.read_bytes())
    bias = json.loads(bias_path.read_bytes())
    columns, weather, source = read_forecasts(benchmark / "weather.csv")
    if columns != SITES or source["sha256"] != bias["weather"]["sha256"]:
        raise ValueError("use the original four-city weather benchmark inputs")
    hist, history_inputs = load_reports([energy / "ieso-2024-20261109/PUB_Demand_2024.csv"])
    recent, demand_inputs = load_reports([benchmark / "PUB_Demand_2026.csv"])
    early = blocks(hist, *TRAIN_2024, weather, purge=True, known_gaps=set())
    late = blocks(recent, *TRAIN_2026, weather, purge=True, known_gaps=set())
    if reservation is None:
        rows, labels, origins, temperatures, _, _ = blocks(
            recent, CALIBRATION_START, SCORE_END, weather, purge=False, known_gaps=set())
        start = SCORE_START
    else:
        holdout_sites, holdout_weather, holdout_source = read_forecasts(weather_path)
        if holdout_sites != SITES:
            raise ValueError("the holdout must contain the same four site columns")
        validate_holdout_weather(holdout_weather)
        holdout_demand, holdout_demand_inputs = load_reports(demand_paths)
        rows, labels, origins, temperatures, _, _ = blocks(
            holdout_demand, WARMUP, HOLDOUT_END, holdout_weather, purge=False, known_gaps=set())
        start = HOLDOUT_START
    scored = np.array([origin >= origin_at(start) for origin in origins])
    forecasts, fixed, hot = replay((early, late), rows, labels, origins, temperatures, reference, scored)
    keys = [iso(origin) for origin, include in zip(origins, scored) if include]
    actual = labels[scored]
    if reservation is None:
        if keys != bias["origins"] or keys != reference["origins"]:
            raise ValueError("the forecasts must use the original matched windows")
        np.testing.assert_array_equal(actual, bias["actual_mw"])
        np.testing.assert_allclose(forecasts["toronto"], bias["forecast_mw"]["rolling_toronto"], atol=1e-8, rtol=0)
        for key, values in fixed.items():
            np.testing.assert_allclose(values, reference["forecasts"][key + "_blend"]["hourly_mw"], atol=1e-8, rtol=0)
    np.testing.assert_array_equal(forecasts["hot_switch"][~hot], forecasts["toronto"][~hot])
    metrics = compare(actual, forecasts, hot, np.isin(keys, bias["operator_origins"]))
    interval = paired_interval(actual, forecasts["toronto"], forecasts["hot_switch"])
    delta = np.abs(forecasts["toronto"] - actual).mean(axis=1) - np.abs(forecasts["hot_switch"] - actual).mean(axis=1)
    result = {"period": "2026 development" if reservation is None else "2027 holdout",
            "runtime_seconds": perf_counter() - began, "protocol": design,
            "bias_result_sha256": digest(bias_path.read_bytes()), "reference_sha256": digest(reference_path.read_bytes()),
            "weather": source, "demand_inputs": history_inputs + demand_inputs,
            "origins": keys, "hot_origins": [key for key, flagged in zip(keys, hot) if flagged],
            "hot_windows_with_lower_hourly_mae": int((delta[hot] > 0).sum()),
            "metrics": metrics, "paired_vs_toronto": interval, "actual_mw": actual.tolist(),
            "forecasts_mw": {key: values.tolist() for key, values in forecasts.items()}}
    if reservation is None:
        warm = metrics["hot"]
        result["qualifies_for_fresh_hot_test"] = (
            warm["hot_switch"]["hourly_mae_mw"] < warm["toronto"]["hourly_mae_mw"] and
            warm["hot_switch"]["hours_over_1000_mw"] <= warm["toronto"]["hours_over_1000_mw"])
    else:
        enough = int(hot.sum()) >= MIN_HOT
        result["holdout_evidence"] = {"demand": holdout_demand_inputs, "weather": holdout_source,
                                      "reservation_sha256": digest(reservation.read_bytes())}
        result["holdout_improves"] = (interval["hourly_reduction_mw"][0] > 0 and
            metrics["hot"]["hot_switch"]["hours_over_1000_mw"] < metrics["hot"]["toronto"]["hours_over_1000_mw"]
            if enough else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reservation", type=Path, help="write for development or read for holdout")
    parser.add_argument("--fresh-weather", type=Path)
    parser.add_argument("--fresh-demand", nargs="+", type=Path)
    args = parser.parse_args()
    if args.reservation and args.output.resolve() == args.reservation.resolve():
        parser.error("output and reservation must use separate paths")
    if args.output.exists():
        parser.error("output exists; choose a new path")
    if args.fresh_weather or args.fresh_demand:
        if not (args.reservation and args.fresh_weather and args.fresh_demand):
            parser.error("holdout needs --reservation, --fresh-weather and --fresh-demand")
        result = evaluate(args.energy, reservation=args.reservation, weather_path=args.fresh_weather,
                          demand_paths=args.fresh_demand)
    else:
        result = evaluate(args.energy)
        if args.reservation and result["qualifies_for_fresh_hot_test"]:
            now = datetime.now(UTC)
            if now >= origin_at(WARMUP):
                raise ValueError("reserve the holdout before warm-up")
            write_json(args.reservation, {**result["protocol"], "reserved_at_utc": iso(now)})
    write_json(args.output, result)
    keys = ("metrics", "paired_vs_toronto", "hot_windows_with_lower_hourly_mae",
            "qualifies_for_fresh_hot_test", "holdout_improves")
    print(json.dumps({key: result[key] for key in keys if key in result}, indent=2))


if __name__ == "__main__":
    main()
