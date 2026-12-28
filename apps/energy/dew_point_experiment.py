"""Compare forecast dew point with the four-city temperature model on 2026 development windows."""

import argparse
import json
from pathlib import Path
import tarfile
from time import perf_counter, sleep
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

import numpy as np

from bias_experiment import rolling_correction
from boosted_demand import origin_at
from demand_experiment import fit_boosted, fit_spline, read_forecasts
from hot_weather_experiment import HOT_C, SITES, compare, protocol
from ieso import HOUR, assumed_available_at, digest, iso, load_reports, write_json
from recent_benchmark import (CALIBRATION_START, SCORE_END, SCORE_START, TRAIN_2024, TRAIN_2026,
                              blocks, paired_interval, with_weather)


def run_url(source, issued):
    url = source.split()[0]
    parsed = urlsplit(url)
    params = parse_qs(parsed.query)
    if (parsed.scheme != "https" or parsed.netloc != "single-runs-api.open-meteo.com"
            or parsed.path != "/v1/forecast" or params.get("models") != ["ecmwf_ifs"]
            or params.get("run") != [issued[:16]] or params.get("hourly") != ["temperature_2m"]
            or "hourly=temperature_2m&" not in url):
        raise ValueError("expected the original single-run forecast request")
    return url.replace("hourly=temperature_2m&", "hourly=temperature_2m%2Cdew_point_2m&")


def read_run(origin, weather, archive, runs, download):
    day = origin.date().isoformat()
    source, issued, available = weather[origin, origin][1]
    url = run_url(source, issued)
    suffix = "-prior18" if issued[11:13] == "18" else ""
    original = archive.extractfile(f"weather/{day}{suffix}.json").read()
    if "sha256=" + digest(original) not in source:
        raise ValueError(f"original weather evidence changed on {day}")
    path = runs / f"{day}.json"
    if download and not path.exists():
        sleep(1.5)
        with urlopen(url, timeout=30) as response:
            raw = response.read(100_001)
        if len(raw) > 100_000:
            raise ValueError("oversized weather response")
    else:
        raw = path.read_bytes()
    before, after = json.loads(original), json.loads(raw)
    if len(before) != len(SITES) or len(after) != len(SITES):
        raise ValueError(f"expected four locations on {day}")
    values = []
    for old, new in zip(before, after, strict=True):
        hourly = new["hourly"]
        if (any(old[key] != new[key] for key in ("latitude", "longitude", "elevation", "utc_offset_seconds"))
                or new["utc_offset_seconds"] != 0 or hourly["time"] != old["hourly"]["time"]
                or any(new["hourly_units"][key] != "°C" for key in ("temperature_2m", "dew_point_2m"))):
            raise ValueError(f"weather site, time or unit mismatch on {day}")
        indices = [hourly["time"].index(iso(origin + step * HOUR)[:16]) for step in range(24)]
        values.append([[hourly[key][i] for key in ("temperature_2m", "dew_point_2m")] for i in indices])
    result = np.asarray(values, dtype=float).transpose(1, 0, 2)
    if not np.isfinite(result).all():
        raise ValueError(f"missing weather on {day}")
    if download and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    return result, {"url": url, "issued_at_utc": issued, "assumed_available_at_utc": available,
                    "sha256": digest(raw)}


def comparison(labels, base, candidate, hot, fall):
    metrics = compare(labels, {"base": base, "dew": candidate}, hot, fall)
    interval = paired_interval(labels, base, candidate)
    halves = [[float(part.mean()) for part in np.array_split(np.abs(prediction - labels).mean(axis=1), 2)]
              for prediction in (base, candidate)]
    gain = 1 - metrics["all"]["dew"]["hourly_mae_mw"] / metrics["all"]["base"]["hourly_mae_mw"]
    qualifies = (gain >= .03 and interval["hourly_reduction_mw"][0] > 0
                 and all(a < b for a, b in zip(halves[1], halves[0], strict=True))
                 and all(metrics[group]["dew"]["hours_over_1000_mw"] <= metrics[group]["base"]["hours_over_1000_mw"]
                         for group in ("all", "hot")))
    return {"metrics": metrics, "interval": interval, "halves": halves, "gain": gain, "qualifies": qualifies,
            "forecasts_mw": {"base": base.tolist(), "dew": candidate.tolist()}}


def evaluate(energy, runs, download=False):
    began = perf_counter()
    benchmark = energy / "benchmark-2026-11-22"
    source = energy / "hot-weather-development-2026-12-12.json"
    saved = json.loads(source.read_bytes())
    design = protocol(energy)
    if saved["period"] != "2026 development" or saved["protocol"] != design:
        raise ValueError("expected the original four-city development inputs and model")
    reference = json.loads((benchmark / "default.json").read_bytes())
    bias = json.loads((energy / "bias-development-2026-11-23.json").read_bytes())
    sites, weather, _ = read_forecasts(benchmark / "weather.csv")
    if sites != SITES:
        raise ValueError("expected four-city temperatures")
    old, _ = load_reports([energy / "ieso-2024-20261109/PUB_Demand_2024.csv"])
    recent, _ = load_reports([benchmark / "PUB_Demand_2026.csv"])
    early = blocks(old, *TRAIN_2024, weather, purge=True, known_gaps=set())
    late = blocks(recent, *TRAIN_2026, weather, purge=True, known_gaps=set())
    rows, actual, origins, temps, _, _ = blocks(
        recent, CALIBRATION_START, SCORE_END, weather, purge=False, known_gaps=set())
    train, loads, train_temp = (np.concatenate((early[i], late[i])) for i in (0, 1, 3))
    all_origins = early[2] + late[2] + origins
    scored = np.asarray([origin >= origin_at(SCORE_START) for origin in origins])
    keys = [iso(origin) for origin, include in zip(origins, scored) if include]
    labels = actual[scored]
    hot = temps[scored, :, 0].max(axis=1) >= HOT_C
    fall = np.isin(keys, bias["operator_origins"])
    if (len(loads) != 426 or len(keys) != 128 or keys != saved["origins"] or fall.sum() != 44
            or [key for key, include in zip(keys, hot) if include] != saved["hot_origins"]):
        raise ValueError("development windows differ from the original comparison")
    np.testing.assert_array_equal(labels, saved["actual_mw"])
    available = [[assumed_available_at(origin + i * HOUR) for i in range(24)] for origin in origins]
    models = {}

    def fit(name, inputs):
        training, scoring = inputs[:len(loads)], inputs[len(loads):]
        columns = sites if inputs.shape[-1] == len(sites) else sites + tuple("dew_" + site for site in sites)
        features, names = with_weather(train, training, columns)
        target, _ = with_weather(rows, scoring, columns)
        tree, model = fit_boosted(features, loads, target, names)
        models[name] = model["model_sha256"]
        spline = fit_spline(train, loads, rows, training, scoring)
        prediction = rolling_correction(origins, actual, (tree + spline) / 2, available)[scored]
        if not np.isfinite(prediction).all():
            raise ValueError("incomplete rolling corrections")
        return prediction

    original = np.concatenate((train_temp, temps))
    control = fit("four_city", original)
    if models["four_city"] != reference["models"]["four_city"]["model_sha256"]:
        raise ValueError("four-city model hash changed")
    np.testing.assert_allclose(control, saved["forecasts_mw"]["four_city"], atol=1e-8, rtol=0)
    if download:
        runs.mkdir(parents=True, exist_ok=True)
    with tarfile.open(benchmark / "provider-evidence.tar.gz") as archive:
        inputs = [read_run(origin, weather, archive, runs, download) for origin in all_origins]
    weather_values = np.stack([values for values, _ in inputs])
    latest, dew = weather_values[..., 0], weather_values[..., 1]
    difference = np.abs(latest - original)
    primary = fit("dew", np.concatenate((original, dew), axis=-1))
    refreshed = fit("refreshed_four_city", latest)
    sensitivity = fit("refreshed_dew", np.concatenate((latest, dew), axis=-1))
    return {"period": "2026 development", "protocol": design, "source_sha256": digest(source.read_bytes()),
            "experiment_sha256": digest(Path(__file__).read_bytes()), "origins": keys,
            "hot_origins": saved["hot_origins"], "actual_mw": labels.tolist(), "models": models,
            "runs": {iso(origin): meta for origin, (_, meta) in zip(all_origins, inputs, strict=True)},
            "temperature_changes": {"count": int(np.count_nonzero(difference)), "total": difference.size,
                                    "mean_absolute_c": float(difference.mean()), "max_absolute_c": float(difference.max())},
            "primary": comparison(labels, control, primary, hot, fall),
            "sensitivity": comparison(labels, refreshed, sensitivity, hot, fall),
            "runtime_seconds": perf_counter() - began}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--energy", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch missing archived runs from Open-Meteo")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = evaluate(args.energy, args.runs, args.download)
    write_json(args.output, result)
    for name in ("primary", "sensitivity"):
        report = result[name]
        print(name, json.dumps({key: report[key] for key in ("metrics", "interval", "halves", "gain", "qualifies")}))


if __name__ == "__main__":
    main()
