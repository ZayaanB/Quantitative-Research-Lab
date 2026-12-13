"""Collect and score paired prospective IFS and GFS Toronto weather inputs."""

import argparse
from datetime import date, datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import build_opener
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np

from bias_experiment import HISTORY, scores
from boosted_demand import feature_rows, origin_at, version
from demand_experiment import TORONTO, fit_boosted, fit_spline, holiday_features, read_forecasts, timestamp
from ieso import (BASE_URL, EST, HOUR, UTC, SameSourceRedirect, assumed_available_at, digest, fetch_report,
                  iso, load_reports, parse_origin, parse_report, write_json)
from recent_benchmark import SCORE_END, TRAIN_2024, TRAIN_2026, blocks, paired_interval, with_weather


START = date(2026, 12, 11)
WINDOWS = 70
MODELS = ("ecmwf_ifs", "gfs_global")
WEATHER_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
LOCAL = ZoneInfo("America/Toronto")
DEPENDENCIES = ("numpy", "scipy", "lightgbm", "python-dateutil")
SOURCES = ("weather_input_trial.py", "bias_experiment.py", "boosted_demand.py", "demand_experiment.py",
           "recent_benchmark.py", "baselines.py", "ieso.py")


def source_hashes():
    return {name: digest(Path(__file__).with_name(name).read_bytes()) for name in SOURCES}


def freeze(archive, energy):
    benchmark = energy / "benchmark-2026-11-22"
    columns, weather, weather_info = read_forecasts(benchmark / "weather.csv")
    raw = (energy / "bias-development-2026-11-23.json").read_bytes()
    bias = json.loads(raw)
    development = [parse_origin(value) for value in bias["origins"]]
    if (columns[0] != TORONTO or weather_info["sha256"] != bias["weather"]["sha256"] or
            SCORE_END > START or any(origin.date() >= SCORE_END for origin in development)):
        raise ValueError("freeze requires the original development archive and disjoint dates")
    history, historical_inputs = load_reports([energy / "ieso-2024-20261109/PUB_Demand_2024.csv"])
    recent, recent_inputs = load_reports([benchmark / "PUB_Demand_2026.csv"])
    early = blocks(history, *TRAIN_2024, weather, purge=True, known_gaps=set())
    late = blocks(recent, *TRAIN_2026, weather, purge=True, known_gaps=set())
    rows, labels, temperatures = (np.concatenate((early[i], late[i])) for i in (0, 1, 3))
    temperatures = temperatures[..., :1]
    train_origins = early[2] + late[2]
    start = origin_at(START)
    if any(assumed_available_at(origin + 23 * HOUR) > start for origin in train_origins):
        raise ValueError("training label overlaps the holdout")
    error = np.asarray(bias["forecast_mw"]["fixed_toronto"]) - bias["actual_mw"]
    adjustment = []
    for hour in range(24):
        eligible = [i for i, origin in enumerate(development)
                    if assumed_available_at(origin + hour * HOUR) <= start]
        if len(eligible) < HISTORY:
            raise ValueError("missing development residuals")
        adjustment.append(float(np.median(error[eligible[-HISTORY:], hour])))
    features, names = with_weather(rows, temperatures, (TORONTO,))
    _, model = fit_boosted(features, labels, features[:1], names)
    if model["model_sha256"] != bias["fixed_boosted_model_sha256"]:
        raise ValueError("fixed blend training did not reproduce the development model")
    archive.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".freeze-", dir=archive) as temporary:
        folder = Path(temporary)
        (folder / "lightgbm.txt").write_text(model["model_text"])
        arrays = folder / "training.npz"
        np.savez_compressed(arrays, rows=rows, labels=labels, temperatures=temperatures)
        manifest = {"holdout_start_est": START.isoformat(), "scoring_windows": WINDOWS, "weather_models": MODELS,
                    "weather_cycle_utc": "00:00", "bias_mw": adjustment, "training_windows": len(rows),
                    "training_periods": [[day.isoformat() for day in span] for span in (TRAIN_2024, TRAIN_2026)],
                    "last_development_origin_utc": iso(max(development)), "development_result_sha256": digest(raw),
                    "training_sha256": digest(arrays.read_bytes()), "lightgbm_sha256": model["model_sha256"],
                    "dependencies": {name: version(name) for name in DEPENDENCIES},
                    "demand_inputs": historical_inputs + recent_inputs, "weather": weather_info,
                    "source_hashes": source_hashes(), "frozen_at_utc": iso(datetime.now(UTC))}
        if timestamp(manifest["frozen_at_utc"]) >= start:
            raise ValueError("freeze must complete before the first holdout cutoff")
        write_json(folder / "manifest.json", manifest)
        folder.rename(archive / "frozen")
    return manifest


def temperatures_at(data, origin):
    if (data["utc_offset_seconds"] != 0 or data["hourly_units"]["temperature_2m"] != "°C" or
            abs(data["latitude"] - 43.6777) > .25 or abs(data["longitude"] + 79.6248) > .25):
        raise ValueError("unexpected weather site, units or timezone")
    times = data["hourly"]["time"]
    values = dict(zip(times, data["hourly"]["temperature_2m"], strict=True))
    result = np.array([values[(origin + i * HOUR).strftime("%Y-%m-%dT%H:%M")] for i in range(24)], dtype=float)
    if len(times) != len(values) or not np.isfinite(result).all():
        raise ValueError("weather run has missing or duplicate hours")
    return result


def weather_receipts(archive, origin):
    directory = archive / "weather"
    directory.mkdir(exist_ok=True)
    final = directory / origin.date().isoformat()
    if not final.exists():
        with TemporaryDirectory(prefix=".weather-", dir=directory) as temporary:
            folder = Path(temporary)
            evidence = {}
            for model in MODELS:
                url = WEATHER_URL + "?" + urlencode({
                    "latitude": 43.6777, "longitude": -79.6248, "hourly": "temperature_2m", "models": model,
                    "run": f"{origin.date()}T00:00", "forecast_days": 2, "timezone": "GMT"})
                with build_opener(SameSourceRedirect()).open(url, timeout=20) as response:
                    raw = response.read(100_001)
                    http_date = response.headers.get("Date")
                received = datetime.now(UTC)
                if received > origin or len(raw) > 100_000:
                    raise ValueError("weather response arrived after cutoff or exceeds the size limit")
                temperatures_at(json.loads(raw), origin)
                (folder / f"{model}.json").write_bytes(raw)
                evidence[model] = {"url": url, "sha256": digest(raw), "received_utc": iso(received),
                                   "http_date": http_date, "cycle_utc": f"{origin.date()}T00:00:00+00:00"}
            write_json(folder / "receipts.json", evidence)
            folder.rename(final)
    return read_weather_receipts(archive, origin, origin)


def read_weather_receipts(archive, origin, deadline):
    final = archive / "weather" / origin.date().isoformat()
    evidence = json.loads((final / "receipts.json").read_bytes())
    cycle = origin.replace(hour=0)
    values = []
    for model in MODELS:
        receipt = evidence[model]
        raw = (final / f"{model}.json").read_bytes()
        if (digest(raw) != receipt["sha256"] or timestamp(receipt["cycle_utc"]) != cycle or
                not cycle <= timestamp(receipt["received_utc"]) <= deadline):
            raise ValueError("weather receipt is invalid")
        values.append(temperatures_at(json.loads(raw), origin))
    return np.asarray(values)[..., None], evidence


def collect(archive, *, weather_only=False):
    now = datetime.now(UTC)
    day = now.astimezone(EST).date()
    origin = origin_at(day)
    if day < START or now >= origin:
        raise ValueError("collect before 08:00 fixed EST on a holdout date")
    frozen = archive / "frozen"
    manifest_raw = (frozen / "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if (manifest["source_hashes"] != source_hashes() or
            manifest["dependencies"] != {name: version(name) for name in DEPENDENCIES}):
        raise ValueError("frozen code or dependency versions changed")
    temperatures, receipts = weather_receipts(archive, origin)
    if weather_only:
        return {"origin_utc": iso(origin), "weather": receipts}
    final = archive / "paired" / day.isoformat()
    final.parent.mkdir(exist_ok=True)
    if final.exists():
        return json.loads((final / "forecast.json").read_bytes())
    years = {day.year, (day - timedelta(days=16)).year}
    with TemporaryDirectory(prefix=".paired-", dir=final.parent) as temporary:
        folder = Path(temporary)
        observations, vintages = {}, {}
        for year in sorted(years):
            filename = f"PUB_Demand_{year}.csv"
            payload, headers = fetch_report(BASE_URL + filename)
            retrieved = datetime.now(UTC)
            if retrieved > origin:
                raise ValueError("demand snapshot arrived after cutoff")
            series, _ = parse_report(payload)
            if any(row.start.astimezone(EST).year != year for row in series):
                raise ValueError(f"wrong delivery year in {filename}")
            observations.update((row.start, row) for row in series)
            (folder / filename).write_bytes(payload)
            vintages[filename] = {"sha256": digest(payload), "received_utc": iso(retrieved), "headers": headers,
                                  "url": BASE_URL + filename}
        base, _ = feature_rows(observations, origin)
        rows = np.array([row + holiday_features((origin + i * HOUR).astimezone(LOCAL).date())
                         for i, row in enumerate(base)])
        rows = np.stack((rows, rows))
        features, names = with_weather(rows, temperatures, (TORONTO,))
        raw_model = (frozen / "lightgbm.txt").read_bytes()
        arrays = frozen / "training.npz"
        if (digest(raw_model) != manifest["lightgbm_sha256"] or
                digest(arrays.read_bytes()) != manifest["training_sha256"]):
            raise ValueError("frozen model data changed")
        boosted = lgb.Booster(model_str=raw_model.decode()).predict(
            features.reshape(-1, len(names)), num_threads=1).reshape(2, 24)
        with np.load(arrays) as train:
            spline = fit_spline(train["rows"], train["labels"], rows, train["temperatures"], temperatures)
        forecasts = np.maximum((boosted + spline) / 2 - manifest["bias_mw"], 0)
        created = datetime.now(UTC)
        if created >= origin or not np.isfinite(forecasts).all():
            raise ValueError("failed to produce finite predictions before cutoff")
        record = {"origin_utc": iso(origin), "created_at_utc": iso(created), "weather": receipts,
                  "demand_vintages": vintages, "manifest_sha256": digest(manifest_raw),
                  "predictions_mw": dict(zip(MODELS, forecasts.tolist(), strict=True))}
        write_json(folder / "forecast.json", record)
        folder.rename(final)
    return record


def score(archive):
    output = archive / "score.json"
    if output.exists():
        return json.loads(output.read_bytes())
    frozen = archive / "frozen" / "manifest.json"
    fingerprint = digest(frozen.read_bytes())
    paired, observed = [], {}
    for path in sorted((archive / "paired").glob("*/forecast.json")):
        raw = path.read_bytes()
        forecast = json.loads(raw)
        origin = parse_origin(forecast["origin_utc"])
        created = timestamp(forecast["created_at_utc"])
        if (origin != origin_at(origin.date()) or origin.date() < START or created >= origin or
                path.parent.name != origin.date().isoformat() or forecast["manifest_sha256"] != fingerprint):
            raise ValueError("forecast is outside the frozen protocol")
        _, receipts = read_weather_receipts(archive, origin, created)
        if receipts != forecast["weather"]:
            raise ValueError("weather receipts differ from the saved forecast")
        for filename, evidence in forecast["demand_vintages"].items():
            payload = (path.parent / filename).read_bytes()
            if digest(payload) != evidence["sha256"]:
                raise ValueError("demand evidence hash differs")
            retrieved = timestamp(evidence["received_utc"])
            for observation in parse_report(payload)[0]:
                if assumed_available_at(observation.start) <= retrieved and observation.start not in observed:
                    observed[observation.start] = observation.demand_mw, evidence
        paired.append((origin, forecast["predictions_mw"], digest(raw)))
    matched = []
    for origin, predictions, record_hash in paired:
        targets = [origin + i * HOUR for i in range(24)]
        if all(target in observed for target in targets):
            actual, evidence = zip(*(observed[target] for target in targets))
            matched.append({"origin_utc": iso(origin), "actual_mw": actual, "predictions_mw": predictions,
                            "forecast_sha256": record_hash, "actual_vintage_sha256": [e["sha256"] for e in evidence]})
    result = {"paired_forecasts": len(paired), "matched_windows": len(matched), "required": WINDOWS}
    if len(matched) >= WINDOWS:
        selected = matched[:WINDOWS]
        actual = np.array([row["actual_mw"] for row in selected])
        control, candidate = (np.array([row["predictions_mw"][key] for row in selected]) for key in MODELS)
        metrics = {}
        for key, model in zip(MODELS, (control, candidate)):
            midday = np.abs((model - actual)[:, 2:8])
            metrics[key] = {**scores(actual, model), "midday_mae_mw": float(midday.mean()),
                            "midday_misses_above_1000_mw": int((midday > 1000).sum())}
        interval = paired_interval(actual, control, candidate)
        result.update(manifest_sha256=fingerprint, matched=selected, metrics=metrics, paired_interval=interval,
                      improves_hourly_mae=interval["hourly_reduction_mw"][0] > 0)
        write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "weather", "collect", "score"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--energy", type=Path, default=Path("Notes-dont-commit/energy"))
    args = parser.parse_args()
    if args.mode == "freeze":
        manifest = freeze(args.archive, args.energy)
        summary = {key: manifest[key] for key in ("holdout_start_est", "scoring_windows", "training_windows")}
    elif args.mode == "weather":
        summary = collect(args.archive, weather_only=True)
    elif args.mode == "collect":
        record = collect(args.archive)
        summary = {"origin_utc": record["origin_utc"], "created_at_utc": record["created_at_utc"]}
        if not (args.archive / "score.json").exists():
            scored = score(args.archive)
            summary.update({key: scored[key] for key in ("paired_forecasts", "matched_windows", "required")})
    else:
        scored = score(args.archive)
        summary = {key: value for key, value in scored.items() if key != "matched"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
