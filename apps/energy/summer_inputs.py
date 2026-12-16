"""Capture and verify inputs for the Ontario summer holdouts without fitting a model."""

import argparse
import csv
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import build_opener

from ieso import (BASE_URL, EST, HEADER, HOUR, UTC, SameSourceRedirect, assumed_available_at, digest,
                  fetch_report, iso, market_midnight, parse_report, write_json)


DAY = timedelta(days=1)
SITES = {"toronto_c": (43.6777, -79.6248), "ottawa_c": (45.3225, -75.6692),
         "london_c": (43.0356, -81.1539), "thunder_bay_c": (48.3719, -89.3239)}
WEATHER_URL = "https://single-runs-api.open-meteo.com/v1/forecast"


class CutoffPassed(ValueError):
    """A late attempt cannot produce a valid receipt."""


def origin_at(day):
    return market_midnight(day) + 8 * HOUR


def weather_url(day):
    return WEATHER_URL + "?" + urlencode({
        "latitude": ",".join(str(pair[0]) for pair in SITES.values()),
        "longitude": ",".join(str(pair[1]) for pair in SITES.values()),
        "hourly": "temperature_2m", "models": "ecmwf_ifs", "run": f"{day}T00:00",
        "forecast_days": 2, "timezone": "GMT"})


def decode_weather(raw, day):
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) != len(SITES):
        raise ValueError("expected hourly weather for all four sites")
    origin = origin_at(day)
    hours = [(origin + i * HOUR).strftime("%Y-%m-%dT%H:%M") for i in range(24)]
    series = []
    for site, record in zip(SITES.values(), data):
        if (record["utc_offset_seconds"] != 0 or record["hourly_units"]["temperature_2m"] != "°C" or
                abs(record["latitude"] - site[0]) > .25 or abs(record["longitude"] - site[1]) > .25):
            raise ValueError("unexpected weather coordinates, units or timezone")
        times = record["hourly"]["time"]
        values = dict(zip(times, record["hourly"]["temperature_2m"], strict=True))
        if len(values) != len(times) or any(h not in values or values[h] is None or not math.isfinite(values[h])
                                            for h in hours):
            raise ValueError("missing, duplicate or invalid weather target")
        series.append([values[h] for h in hours])
    return list(zip(*series, strict=True))


def fetch_weather(url):
    with build_opener(SameSourceRedirect()).open(url, timeout=30) as response:
        raw = response.read(100_001)
        headers = {key: response.headers.get(key) for key in ("Date", "Last-Modified", "ETag")}
    if len(raw) > 100_000:
        raise ValueError("weather response exceeds size limit")
    return raw, headers


def decode_demand(raw, day):
    rows, _ = parse_report(raw)
    if all(row.start != market_midnight(day) - HOUR for row in rows):
        raise ValueError("previous day's complete demand is not published yet")
    if any(row.start.astimezone(EST).year != day.year for row in rows):
        raise ValueError("unexpected annual demand year")
    csv_rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    for row in csv_rows:
        if row == HEADER:
            break
    return {row.start: source for row, source in zip(rows, csv_rows, strict=True)}


def verified(folder, day, kind):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    cutoff = origin_at(day)
    cycle = cutoff.replace(hour=0)
    url = weather_url(day) if kind == "weather" else BASE_URL + f"PUB_Demand_{day.year}.csv"
    if receipt["origin_utc"] != iso(cutoff) or receipt["url"] != url:
        raise ValueError("snapshot identifier or provider URL differs")
    raw = (folder / "raw").read_bytes()
    stamp = datetime.fromisoformat(receipt["received_utc"])
    if digest(raw) != receipt["sha256"] or not cycle <= stamp < cutoff:
        raise ValueError(f"{kind} checksum or pre-cutoff receipt is invalid for {day}")
    if kind == "weather":
        return receipt, decode_weather(raw, day)
    modified = parsedate_to_datetime(receipt["headers"]["Last-Modified"])
    if not cycle <= modified <= stamp:
        raise ValueError(f"latest demand publication time is invalid for {day}")
    return receipt, decode_demand(raw, day)


def capture_provider(final, day, kind, url, fetch, clock):
    if final.exists():
        return verified(final, day, kind)[0]
    cutoff = origin_at(day)
    with TemporaryDirectory(prefix=".capture-", dir=final.parent) as staging:
        folder = Path(staging)
        raw, headers = fetch(url)
        received = clock()
        if received >= cutoff:
            raise CutoffPassed(f"{kind} download crossed the 08:00 fixed EST cutoff")
        (folder / "raw").write_bytes(raw)
        receipt = {"origin_utc": iso(cutoff), "url": url, "received_utc": iso(received),
                   "sha256": digest(raw), "headers": headers}
        write_json(folder / "receipt.json", receipt)
        verified(folder, day, kind)
        folder.rename(final)
    return receipt


def capture(archive, *, clock=lambda: datetime.now(UTC), get_weather=fetch_weather, get_demand=fetch_report):
    started = clock()
    day = started.astimezone(EST).date()
    cutoff = origin_at(day)
    if started >= cutoff:
        raise CutoffPassed("the 08:00 fixed EST cutoff has passed")
    daily = archive / day.isoformat()
    daily.mkdir(parents=True, exist_ok=True)
    receipts = {}
    endpoints = (("demand", BASE_URL + f"PUB_Demand_{day.year}.csv", get_demand),
                 ("weather", weather_url(day), get_weather))
    failure = None
    for kind, url, fetch in endpoints:
        try:
            receipts[kind] = capture_provider(daily / kind, day, kind, url, fetch, clock)
        except CutoffPassed:
            raise
        except (OSError, ValueError, KeyError, TypeError) as error:
            failure = failure or error
    if failure is not None:
        raise failure
    return receipts


def export(archive, output, first, end):
    """Build one input bundle for origins [first, end) and their complete lag and label history."""
    if first >= end or first.year != (end + DAY).year:
        raise ValueError("choose a nonempty summer-origin span within one calendar year")
    if output.exists():
        raise ValueError("export already exists; choose a new output path")
    first_origin = origin_at(first)
    first_hour = first_origin - 336 * HOUR
    last_hour = origin_at(end) - HOUR
    demand_rows, weather_rows, evidence = {}, [], {}
    for offset in range((end - first).days + 2):
        day = first + offset * DAY
        daily = archive / day.isoformat()
        receipt, demand = verified(daily / "demand", day, "demand")
        evidence[day.isoformat()] = {"demand": receipt}
        # The first snapshot supplies already-released lag history. Later hours
        # use their first archived file, received by their modeled release cutoff.
        publication = datetime.fromisoformat(receipt["received_utc"])
        for hour, row in demand.items():
            if (first_hour <= hour <= last_hour and hour not in demand_rows and
                    publication <= max(first_origin, assumed_available_at(hour))):
                demand_rows[hour] = row
        if day >= end:
            continue
        origin = origin_at(day)
        meta, temps = verified(daily / "weather", day, "weather")
        evidence[day.isoformat()]["weather"] = meta
        source = f"{meta['url']} sha256={meta['sha256']} availability=recorded_receipt"
        for index, values in enumerate(temps):
            weather_rows.append((iso(origin), iso(origin + index * HOUR), iso(origin.replace(hour=0)),
                                 meta["received_utc"], source, *values))
    targets = [first_hour + i * HOUR for i in range((last_hour - first_hour) // HOUR + 1)]
    missing = [hour for hour in targets if hour not in demand_rows]
    if missing:
        raise ValueError(f"{len(missing)} missing on-time demand hours, first {iso(missing[0])}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".export-", dir=output.parent) as staging:
        folder = Path(staging)
        with (folder / "weather.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("origin_utc", "target_start_utc", "issued_at_utc", "available_at_utc", "source", *SITES))
            writer.writerows(weather_rows)
        with (folder / "demand.csv").open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(demand_rows[hour] for hour in targets)
        result = {"first_origin_est": first.isoformat(), "end_exclusive_est": end.isoformat(),
                  "forecast_hours": len(weather_rows), "demand_hours": len(targets),
                  "sha256": {name: digest((folder / name).read_bytes()) for name in ("weather.csv", "demand.csv")},
                  "receipts": evidence}
        write_json(folder / "inputs.json", result)
        folder.rename(output)
    return {key: value for key, value in result.items() if key != "receipts"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("capture")
    run = modes.add_parser("export")
    run.add_argument("--start", type=date.fromisoformat, required=True)
    run.add_argument("--end", type=date.fromisoformat, required=True, help="exclusive origin date")
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (capture(args.archive) if args.mode == "capture" else
                  export(args.archive, args.output, args.start, args.end))
    except CutoffPassed as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(75) from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
