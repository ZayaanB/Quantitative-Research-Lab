"""Capture and score the separate 2028 Ontario dew-point holdout."""

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

import dew_point_experiment as development
import summer_inputs as summer
from bias_experiment import rolling_correction
from demand_experiment import fit_boosted, fit_spline, read_forecasts
from hot_weather_experiment import HOT_C, MIN_HOT, SITES, compare, protocol
from ieso import EST, HOUR, UTC, Observation, assumed_available_at, digest, iso, load_reports, write_json
from recent_benchmark import TRAIN_2024, TRAIN_2026, blocks, paired_interval, with_weather


WARMUP = date(2028, 5, 15)
START = date(2028, 6, 15)
END = date(2028, 9, 16)
DAY = timedelta(days=1)
RESERVATION = Path(__file__).with_name("dew-point-holdout-2028.json")
DEVELOPMENT = "archive/dew-point-development-2026-12-28"
DEW_SITES = tuple("dew_" + site for site in SITES)


def design(energy):
    base = protocol(energy)
    report = (energy / DEVELOPMENT / "result.json").read_bytes()
    saved = json.loads(report)
    if (saved["protocol"] != base or not saved["primary"]["qualifies"]
            or saved["experiment_sha256"] != digest(Path(development.__file__).read_bytes())):
        raise ValueError("expected the qualifying four-city development experiment")
    files = (Path(__file__), Path(summer.__file__), Path(development.__file__))
    return {
        "warmup_start_est": WARMUP.isoformat(), "score_start_est": START.isoformat(),
        "score_end_exclusive_est": END.isoformat(), "last_demand_capture_est": (END + DAY).isoformat(),
        "windows": (END - START).days, "training_windows": 426, "sites": list(SITES),
        "weather": "ECMWF IFS 00 UTC, temperature_2m and dew_point_2m in one response before 08:00 fixed EST",
        "demand": "First on-time IESO vintage per hour, including 336 hours of initial lag history",
        "models": {key: saved["models"][key] for key in ("four_city", "dew")},
        "fit": "Original temperatures plus archived dew point for challenger, equal LightGBM and spline weights",
        "correction": "Separate median of last 28 released fixed-model errors per lead hour",
        "hot_threshold_c": HOT_C, "minimum_hot_windows": MIN_HOT,
        "criteria": {"minimum_relative_hourly_mae_reduction": 0.03,
                     "paired_95_percent_lower_reduction_mw": "strictly positive",
                     "bootstrap": "2000 paired circular seven-day blocks, seed 42",
                     "halves": "strictly lower hourly MAE in both chronological halves (47 and 46)",
                     "misses": "No increase in hours with absolute error above 1000 MW overall or on hot windows",
                     "review": "Report WAPE, bias, peak size and timing errors before adoption"},
        "development_sha256": digest(report), "development_inputs": base["development_inputs"],
        "dependencies": base["dependencies"],
        "source_hashes": base["source_hashes"] | {path.name: digest(path.read_bytes()) for path in files},
    }


def validate(energy):
    frozen = json.loads(RESERVATION.read_bytes())
    reserved = datetime.fromisoformat(frozen.pop("reserved_at_utc"))
    if reserved.utcoffset() != timedelta(0) or reserved >= summer.origin_at(WARMUP) or frozen != design(energy):
        raise ValueError("invalid reservation time or changed holdout protocol")
    return frozen


def weather_url(day):
    return development.run_url(summer.weather_url(day), f"{day}T00:00")


def decode_weather(raw, day):
    temperatures = summer.decode_weather(raw, day)
    origin = summer.origin_at(day)
    dew = []
    for record in json.loads(raw):
        hourly = record["hourly"]
        if record["hourly_units"]["dew_point_2m"] != "°C":
            raise ValueError("unexpected dew point units")
        values = dict(zip(hourly["time"], hourly["dew_point_2m"], strict=True))
        dew.append([values[(origin + i * HOUR).strftime("%Y-%m-%dT%H:%M")] for i in range(24)])
    combined = np.column_stack((temperatures, np.asarray(dew, dtype=float).T))
    if not np.isfinite(combined).all():
        raise ValueError("missing or invalid weather")
    return combined


def verified_weather(folder, day):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    raw = (folder / "raw").read_bytes()
    origin = summer.origin_at(day)
    stamp = datetime.fromisoformat(receipt["received_utc"])
    if (receipt["origin_utc"] != iso(origin) or receipt["url"] != weather_url(day)
            or receipt["sha256"] != digest(raw) or not origin.replace(hour=0) <= stamp < origin):
        raise ValueError(f"invalid weather receipt for {day}")
    return receipt, decode_weather(raw, day)


def capture_weather(daily, day, clock):
    folder = daily / "weather"
    if not folder.exists():
        with TemporaryDirectory(dir=daily) as temporary:
            staging = Path(temporary)
            raw, headers = summer.fetch_weather(weather_url(day))
            receipt = {"origin_utc": iso(summer.origin_at(day)), "url": weather_url(day),
                       "received_utc": iso(clock()), "sha256": digest(raw), "headers": headers}
            (staging / "raw").write_bytes(raw)
            write_json(staging / "receipt.json", receipt)
            verified_weather(staging, day)
            staging.rename(folder)
    return verified_weather(folder, day)[0]


def capture(archive, clock=lambda: datetime.now(UTC)):
    day = clock().astimezone(EST).date()
    if not WARMUP <= day <= END + DAY or clock() >= summer.origin_at(day):
        raise ValueError("capture requires a reserved day before 08:00 fixed EST")
    daily = archive / day.isoformat()
    daily.mkdir(parents=True, exist_ok=True)
    receipts = {}
    try:
        receipts["demand"] = summer.capture_provider(
            daily / "demand", day, "demand", summer.BASE_URL + f"PUB_Demand_{day.year}.csv",
            summer.fetch_report, clock)
    except (OSError, ValueError, KeyError, TypeError):
        if day < END and clock() < summer.origin_at(day):
            capture_weather(daily, day, clock)
        raise
    if day < END:
        receipts["weather"] = capture_weather(daily, day, clock)
    return receipts


def inputs(archive):
    first = summer.origin_at(WARMUP)
    last = summer.origin_at(END)
    demand, weather, receipts = {}, {}, {}
    for offset in range((END - WARMUP).days + 2):
        day = WARMUP + offset * DAY
        daily = archive / day.isoformat()
        receipt, rows = summer.verified(daily / "demand", day, "demand")
        receipts[str(day)] = {"demand": receipt}
        received = datetime.fromisoformat(receipt["received_utc"])
        for hour, row in rows.items():
            if (first - 336 * HOUR <= hour < last and hour not in demand
                    and received <= max(first, assumed_available_at(hour))):
                demand[hour] = Observation(hour, float(row[3]))
        if day < END:
            meta, values = verified_weather(daily / "weather", day)
            receipts[str(day)]["weather"] = meta
            origin = summer.origin_at(day)
            source = (meta["url"], iso(origin.replace(hour=0)), meta["received_utc"])
            for i, row in enumerate(values):
                weather[origin, origin + i * HOUR] = row, source
    if len(demand) != (last - first) // HOUR + 336:
        raise ValueError("incomplete on-time demand history or labels")
    return demand, weather, receipts


def training(energy):
    benchmark = energy / "benchmark-2026-11-22"
    saved = json.loads((energy / DEVELOPMENT / "result.json").read_bytes())
    sites, weather, _ = read_forecasts(benchmark / "weather.csv")
    if sites != SITES:
        raise ValueError("unexpected training sites")
    old, _ = load_reports([energy / "ieso-2024-20261109/PUB_Demand_2024.csv"])
    recent, _ = load_reports([benchmark / "PUB_Demand_2026.csv"])
    early = blocks(old, *TRAIN_2024, weather, purge=True, known_gaps=set())
    late = blocks(recent, *TRAIN_2026, weather, purge=True, known_gaps=set())
    rows, labels, temperatures = (np.concatenate((early[i], late[i])) for i in (0, 1, 3))
    origins = early[2] + late[2]
    if len(origins) != 426 or max(assumed_available_at(o + 23 * HOUR) for o in origins) >= summer.origin_at(WARMUP):
        raise ValueError("unexpected training windows")
    dew = []
    with tarfile.open(benchmark / "provider-evidence.tar.gz") as archive:
        for origin in origins:
            values, meta = development.read_run(origin, weather, archive, energy / DEVELOPMENT / "runs", False)
            if meta != saved["runs"][iso(origin)]:
                raise ValueError("training weather differs from the archived comparison")
            dew.append(values[..., 1])
    return rows, labels, np.concatenate((temperatures, np.stack(dew)), axis=2)


def evaluate(energy, archive):
    frozen = validate(energy)
    if datetime.now(UTC) < summer.origin_at(END + DAY):
        raise ValueError("the last demand window has not matured")
    demand, weather, receipts = inputs(archive)
    rows, actual, origins, values, _, _ = blocks(demand, WARMUP, END, weather, purge=False, known_gaps=set())
    train, labels, training_weather = training(energy)
    scored = np.asarray([origin >= summer.origin_at(START) for origin in origins])
    if scored.sum() != frozen["windows"]:
        raise ValueError("incomplete holdout")
    available = [[assumed_available_at(origin + i * HOUR) for i in range(24)] for origin in origins]
    predictions = {}
    for key, columns in (("four_city", SITES), ("dew", SITES + DEW_SITES)):
        fit_weather = training_weather[..., :len(columns)]
        forecast_weather = values[..., :len(columns)]
        features, names = with_weather(train, fit_weather, columns)
        target, _ = with_weather(rows, forecast_weather, columns)
        tree, model = fit_boosted(features, labels, target, names)
        if model["model_sha256"] != frozen["models"][key]:
            raise ValueError(f"changed {key} fit")
        spline = fit_spline(train, labels, rows, fit_weather, forecast_weather)
        predictions[key] = rolling_correction(origins, actual, (tree + spline) / 2, available)[scored]
        if not np.isfinite(predictions[key]).all():
            raise ValueError("incomplete rolling correction")
    hot = values[scored, :, 0].max(axis=1) >= HOT_C
    result = score_predictions(actual[scored], predictions, hot)
    return {**result, "reservation_sha256": digest(RESERVATION.read_bytes()), "receipts": receipts,
            "origins": [iso(o) for o, include in zip(origins, scored) if include],
            "hot_windows": int(hot.sum()), "actual_mw": actual[scored].tolist()}


def score_predictions(actual, predictions, hot):
    base, dew = predictions["four_city"], predictions["dew"]
    if not hot.any():
        return {"qualifies": False, "outcome": "insufficient hot windows",
                "metrics": compare(actual, {"base": base, "dew": dew}, hot, hot),
                "interval": paired_interval(actual, base, dew),
                "forecasts_mw": {"base": base.tolist(), "dew": dew.tolist()}}
    result = development.comparison(actual, base, dew, hot, np.zeros_like(hot))
    if hot.sum() < MIN_HOT:
        result.update(qualifies=False, outcome="insufficient hot windows")
    else:
        result["outcome"] = "criterion met" if result["qualifies"] else "criterion not met"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "score"))
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "capture":
        validate(args.energy)
        print(json.dumps(capture(args.archive)))
    else:
        output = args.archive / "result.json"
        if output.exists():
            parser.error("holdout already scored")
        result = evaluate(args.energy, args.archive)
        write_json(output, result)
        print(json.dumps({key: result[key] for key in ("outcome", "hot_windows", "metrics")}))


if __name__ == "__main__":
    main()
