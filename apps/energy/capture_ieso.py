"""Archive the latest eligible IESO forecasts and grow a fresh matched dataset."""

import argparse
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
import fcntl
import gzip
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.request import Request, build_opener

from adequacy_input import BASE, decode
from bias_experiment import FRESH_START, fresh
from boosted_demand import origin_at
from ieso import (BASE_URL, EST, HOUR, MAX_BYTES, NOTICE, UTC, SameSourceRedirect,
                  assumed_available_at, digest, fetch_report, iso, parse_origin, parse_report, provenance, write_json)


DAY = timedelta(days=1)
INDEX_LIMIT = 16_000_000
ENTRY = re.compile(rb'href="(PUB_Adequacy3_(\d{8})_v(\d+)\.xml)">[^<]+</a>\s+'
                   rb'(\d\d-[A-Za-z]+-\d{4} \d\d:\d\d)')


def download(url, limit):
    request = Request(url, headers={"User-Agent": "Ontario-demand-research/1.0", "Cache-Control": "no-cache"})
    with build_opener(SameSourceRedirect()).open(request, timeout=30) as response:
        raw = response.read(limit + 1)
        headers = {key: response.headers.get(key) for key in ("Last-Modified", "ETag", "Date")}
        retrieved = datetime.now(UTC)
    if len(raw) > limit:
        raise ValueError(f"oversized IESO response: {url}")
    return raw, {**headers, "url": url, "retrieved_at_utc": iso(retrieved), "sha256": digest(raw)}


def index_versions(raw):
    days = {}
    for name, delivery, version, listed in ENTRY.findall(raw):
        day = datetime.strptime(delivery.decode(), "%Y%m%d").date()
        stamp = datetime.strptime(listed.decode(), "%d-%b-%Y %H:%M").replace(tzinfo=EST)
        days.setdefault(day, []).append((stamp, int(version), name.decode()))
    if not days:
        raise ValueError("no versioned XML in IESO index")
    return {day: sorted(entries, reverse=True) for day, entries in days.items()}


def reports_at(day, versions, directory, fetch=download):
    origin = origin_at(day)
    reports = []
    for delivery in (day, day + DAY):
        for listed, _, name in versions.get(delivery, []):
            if listed > origin:
                continue
            raw, metadata = fetch(BASE + name, MAX_BYTES)
            modified = parsedate_to_datetime(metadata["Last-Modified"])
            issued, hours = decode(raw)
            if (modified.utcoffset() is None or issued > modified or
                    modified.replace(second=0, microsecond=0) != listed or
                    min(hours).astimezone(EST).date() != delivery):
                raise ValueError(f"IESO index, HTTP or XML metadata disagree for {name}")
            if modified > origin:
                continue
            if not (directory / name).exists():
                (directory / name).write_bytes(raw)
            elif digest((directory / name).read_bytes()) != digest(raw):
                raise ValueError(f"versioned IESO report changed during capture: {name}")
            reports.append({**metadata, "file": name, "issued_at_utc": iso(issued),
                            "last_modified_utc": iso(modified),
                            "hours": {iso(t): mw for t, mw in hours.items() if origin <= t < origin + DAY}})
            break
    return reports


def demand_vintage(year, directory):
    filename = f"PUB_Demand_{year}.csv"
    url = BASE_URL + filename
    raw, headers = fetch_report(url)
    retrieved = datetime.now(UTC)
    rows, _ = parse_report(raw)
    if any(row.start.astimezone(EST).year != year for row in rows):
        raise ValueError(f"unexpected year in {filename}")
    (directory / filename).write_bytes(raw)
    return ({row.start: row.demand_mw for row in rows}, retrieved,
            {"file": filename, "url": url, "headers": headers, "sha256": digest(raw),
             "retrieved_at_utc": iso(retrieved)})


def capture(root, through):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return capture_locked(root, through)


def capture_locked(root, through):
    now = datetime.now(UTC)
    if not FRESH_START <= through or origin_at(through) > now:
        raise ValueError("capture must end at an elapsed 08:00 EST origin in the fresh period")
    archives = sorted(root.glob("run-*/dataset.json"))
    previous = json.loads(archives[-1].read_bytes()) if archives else {}
    forecasts = previous.get("forecasts", {})
    matched = {row["origin_utc"]: row for row in previous.get("matched", [])}
    final = root / ("run-" + now.strftime("%Y%m%dT%H%M%S%fZ"))
    with TemporaryDirectory(prefix=".capture-", dir=root) as pending:
        directory = Path(pending)
        index, metadata = download(BASE, INDEX_LIMIT)
        (directory / "adequacy-index.html.gz").write_bytes(gzip.compress(index))
        versions = index_versions(index)
        missing = []
        for offset in range((through - FRESH_START).days + 1):
            day = FRESH_START + offset * DAY
            origin_key = iso(origin_at(day))
            if origin_key in forecasts:
                continue
            reports = reports_at(day, versions, directory)
            if len(reports) == 2:
                forecasts[origin_key] = {"archive": final.name, "reports": reports}
            else:
                missing.append({"origin_utc": origin_key, "reports": reports})

        pending_origins = [parse_origin(key) for key in sorted(forecasts.keys() - matched.keys())]
        ready = [origin for origin in pending_origins if assumed_available_at(origin + 23 * HOUR) <= now]
        years = {now.astimezone(EST).year}
        years.update(t.astimezone(EST).year for origin in ready for t in (origin, origin + 23 * HOUR))
        demand = {year: demand_vintage(year, directory) for year in sorted(years)}
        for origin in ready:
            targets = [origin + hour * HOUR for hour in range(24)]
            vintages = [demand[t.astimezone(EST).year] for t in targets]
            if any(t not in vintage[0] for t, vintage in zip(targets, vintages)):
                continue
            key = iso(origin)
            hours = {target: mw for report in forecasts[key]["reports"] for target, mw in report["hours"].items()}
            matched[key] = {"origin_utc": key, "ieso_mw": [hours[iso(t)] for t in targets],
                            "actual_mw": [vintage[0][t] for t, vintage in zip(targets, vintages)],
                            "actual_available_at_utc": [iso(max(assumed_available_at(t), vintage[1]))
                                                        for t, vintage in zip(targets, vintages)],
                            "actual_archive": final.name}

        dataset = {"schema_version": 1, "notice": NOTICE, "as_of_utc": iso(datetime.now(UTC)),
                   "through_est": through.isoformat(), "adequacy_index": metadata,
                   "demand_vintages": [vintage[2] for vintage in demand.values()],
                   "forecasts": forecasts, "incomplete_forecasts": missing,
                   "matched": [matched[key] for key in sorted(matched)], **provenance()}
        for name in ("capture_ieso.py", "adequacy_input.py", "bias_experiment.py"):
            dataset["source_hashes"][f"apps/energy/{name}"] = digest(Path(__file__).with_name(name).read_bytes())
        write_json(directory / "dataset.json", dataset)
        directory.rename(final)
    return {"dataset": str(final / "dataset.json"), "forecast_windows": len(forecasts),
            "matched_windows": len(matched), "incomplete_forecasts": len(missing)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--through", type=date.fromisoformat)
    parser.add_argument("--trial-output", type=Path, help="save the frozen IESO trial when the holdout is complete")
    args = parser.parse_args()
    now = datetime.now(EST)
    through = args.through or now.date() - (DAY if now.hour < 8 else timedelta())
    summary = capture(args.archive, through)
    if args.trial_output is not None and not args.trial_output.exists():
        result = fresh(Path(summary["dataset"]))
        summary["eligible_trial_windows"] = result["eligible_windows"]
        if "metrics" in result:
            try:
                write_json(args.trial_output, result)
            except FileExistsError:
                pass
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
