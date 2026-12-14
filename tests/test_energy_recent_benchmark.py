from datetime import date, timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "energy"))

from boosted_demand import origin_at
from bias_experiment import HISTORY, fresh, rolling_correction, scores
from capture_ieso import index_versions, reports_at
from hot_weather_experiment import validate_holdout_weather
from ieso import HOUR, assumed_available_at, digest, iso, write_json
from midday_experiment import MIDDAY, adjust_midday
from recent_benchmark import blocks, operator_values, paired_interval
from separate_peak_hour import median_hour, timing_intervals
from weather_input_trial import MODELS, START, score as score_weather


class RecentBenchmarkTests(unittest.TestCase):
    def test_peak_hour_holdout_uses_median_hour_and_paired_hot_windows(self):
        weights = np.zeros((1, 24))
        weights[0, [4, 7, 17]] = [1, 2, 3]
        self.assertEqual(median_hour(weights).tolist(), [7])

        hot = np.tile([True, False, False, False], 20)
        actual = np.full(20, 9)
        predictions = {"four_city_argmax": actual + 3, "toronto_argmax": actual - 2,
                       "separate_peak_model": actual + 1}
        self.assertEqual(timing_intervals(hot, actual, predictions),
                         {"four_city_argmax": [2, 2], "toronto_argmax": [1, 1]})
        hot[:8] = False
        self.assertIsNone(timing_intervals(hot, actual[2:], {k: v[2:] for k, v in predictions.items()}))

    def test_hot_weather_holdout_requires_the_declared_ifs_run(self):
        origin = origin_at(date(2027, 6, 15))
        cycle = origin.replace(hour=0)
        url = "https://single-runs-api.open-meteo.com/v1/forecast?models=ecmwf_ifs&run=2027-06-15T00%3A00"
        available = iso(origin - HOUR)
        validate_holdout_weather({(origin, origin): (None, (url, iso(cycle), available))})
        with self.assertRaisesRegex(ValueError, "00 UTC ECMWF IFS"):
            gfs = url.replace("ecmwf_ifs", "gfs_global")
            validate_holdout_weather({(origin, origin): (None, (gfs, iso(cycle), available))})
        with self.assertRaisesRegex(ValueError, "00 UTC ECMWF IFS"):
            earlier = url.replace("2027-06-15", "2027-06-14")
            validate_holdout_weather({(origin, origin): (None, (earlier, iso(cycle), available))})

    def test_weather_score_requires_canonical_origin_and_unchanged_receipts(self):
        origin = origin_at(START)
        captured = origin - HOUR
        forecast_weather = {"utc_offset_seconds": 0, "latitude": 43.68, "longitude": -79.62,
                            "hourly_units": {"temperature_2m": "°C"},
                            "hourly": {"time": [(origin + h * HOUR).strftime("%Y-%m-%dT%H:%M")
                                                for h in range(24)], "temperature_2m": [10] * 24}}
        raw = json.dumps(forecast_weather).encode()
        with tempfile.TemporaryDirectory() as temporary:
            archive = Path(temporary)
            manifest = archive / "frozen" / "manifest.json"
            write_json(manifest, {})
            weather = archive / "weather" / START.isoformat()
            evidence = {model: {"sha256": digest(raw), "received_utc": iso(captured),
                                "cycle_utc": iso(origin.replace(hour=0))} for model in MODELS}
            write_json(weather / "receipts.json", evidence)
            for model in MODELS:
                (weather / f"{model}.json").write_bytes(raw)
            record = {"origin_utc": iso(origin), "created_at_utc": iso(captured),
                      "manifest_sha256": digest(manifest.read_bytes()), "weather": evidence,
                      "demand_vintages": {}, "predictions_mw": {model: [10_000] * 24 for model in MODELS}}
            write_json(archive / "paired" / START.isoformat() / "forecast.json", record)
            self.assertEqual(score_weather(archive)["paired_forecasts"], 1)
            altered = weather / f"{MODELS[0]}.json"
            altered.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "weather receipt is invalid"):
                score_weather(archive)
            altered.write_bytes(raw)
            write_json(archive / "paired" / "duplicate" / "forecast.json", record)
            with self.assertRaisesRegex(ValueError, "outside the frozen protocol"):
                score_weather(archive)

    def test_midday_adjustment_waits_for_released_labels_and_limits_changed_hours(self):
        start = origin_at(date(2026, 7, 15))
        origins = [start + timedelta(days=day) for day in range(HISTORY + 3)]
        baseline = np.full((len(origins), 24), 10_000.0)
        temperatures = np.broadcast_to(np.linspace(16, 25, 24), baseline.shape).copy()
        temperatures += np.linspace(0, 8, len(origins))[:, None]
        actual = baseline + 100 * (temperatures - 18)
        predicted, fits = adjust_midday(origins, actual, baseline, temperatures)
        np.testing.assert_array_equal(predicted[:HISTORY], baseline[:HISTORY])
        hours = np.ones(24, dtype=bool)
        hours[MIDDAY] = False
        np.testing.assert_array_equal(predicted[:, hours], baseline[:, hours])
        self.assertEqual(fits[iso(origins[HISTORY])]["training_windows"], HISTORY)
        self.assertFalse(np.array_equal(predicted[HISTORY, MIDDAY], baseline[HISTORY, MIDDAY]))
        actual[HISTORY:] += 5_000
        changed, _ = adjust_midday(origins, actual, baseline, temperatures)
        np.testing.assert_array_equal(changed[:HISTORY + 1], predicted[:HISTORY + 1])

        delayed_hour = origins[HISTORY - 1] + (MIDDAY.stop - 1) * HOUR

        def release_with_delay(hour):
            if hour == delayed_hour:
                return origins[HISTORY + 1]
            return assumed_available_at(hour)

        with patch("midday_experiment.assumed_available_at", side_effect=release_with_delay):
            delayed, fits = adjust_midday(origins, actual, baseline, temperatures)
        np.testing.assert_array_equal(delayed[HISTORY], baseline[HISTORY])
        self.assertNotIn(iso(origins[HISTORY]), fits)
        self.assertEqual(fits[iso(origins[HISTORY + 1])]["training_windows"], HISTORY + 1)

    def test_rolling_correction_obeys_each_hours_availability(self):
        start = origin_at(date(2026, 7, 1))
        origins = [start + timedelta(days=day) for day in range(HISTORY + 3)]
        actual = np.full((len(origins), 24), 10_000.0)
        forecast = actual + 100 * np.arange(len(origins))[:, None]
        available = [[assumed_available_at(origin + hour * HOUR) for hour in range(24)]
                     for origin in origins]
        adjusted = rolling_correction(origins, actual, forecast, available)
        self.assertTrue(np.isfinite(adjusted[HISTORY, :16]).all())
        self.assertTrue(np.isnan(adjusted[HISTORY, 16:]).all())
        i = HISTORY + 2
        np.testing.assert_allclose(forecast[i, :16] - adjusted[i, :16], 1550)
        np.testing.assert_allclose(forecast[i, 16:] - adjusted[i, 16:], 1450)
        actual[-2, 16:] = 1
        np.testing.assert_equal(rolling_correction(origins, actual, forecast, available)[-1], adjusted[-1])

    def test_fresh_result_requires_full_holdout_and_counts_strict_misses(self):
        start = origin_at(date(2026, 11, 20))
        rows = []
        for day in range(HISTORY + 71):
            origin = start + timedelta(days=day)
            rows.append({"origin_utc": iso(origin), "actual_mw": [10_000] * 24, "ieso_mw": [10_200] * 24,
                         "actual_available_at_utc": [iso(assumed_available_at(origin + h * HOUR))
                                                     for h in range(24)]})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "dataset.json"
            path.write_text(json.dumps({"matched": rows[:-1]}))
            self.assertEqual(fresh(path)["eligible_windows"], 69)
            self.assertNotIn("metrics", fresh(path))
            path.write_text(json.dumps({"matched": rows}))
            result = fresh(path)
            self.assertTrue(result["meets_hourly_improvement_rule"])
            self.assertEqual(result["metrics"]["corrected_ieso"]["hourly_mae_mw"], 0)
        actual = np.full((1, 24), 10_000)
        self.assertEqual(scores(actual, actual + 1_000)["hours_over_1000_mw"], 0)
        self.assertEqual(scores(actual, actual + 1_001)["peaks_over_1000_mw"], 1)

    def test_capture_rejects_version_later_in_the_cutoff_minute(self):
        day = date(2026, 11, 20)
        versions = index_versions(b"""
<a href="PUB_Adequacy3_20261120_v2.xml">new</a> 20-Nov-2026 08:00
<a href="PUB_Adequacy3_20261120_v1.xml">old</a> 20-Nov-2026 07:32
<a href="PUB_Adequacy3_20261121_v4.xml">other</a> 20-Nov-2026 07:31
""")
        # HTTP dates are UTC. The index and XML are fixed EST, five hours behind.
        stamps = {1: ("07:30:00", "12:32:00"), 2: ("08:00:00", "13:00:01"),
                  4: ("07:29:00", "12:31:00")}

        def fetch(url, limit):
            name = url.rsplit("/", 1)[-1]
            version = int(name[-5])
            created, modified = stamps[version]
            ending = "21" if version == 4 else "20"
            rows = "".join(f"<Demand><DeliveryHour>{h}</DeliveryHour><EnergyMW>{h + 10000}</EnergyMW></Demand>"
                           for h in range(1, 25))
            xml = f"""<Document xmlns="http://www.ieso.ca/schema" docID="Adequacy3">
<DocHeader><CreatedAt>2026-11-20T{created}</CreatedAt></DocHeader>
<DocBody><DeliveryDate>2026-11-{ending}</DeliveryDate><ForecastDemand><OntarioDemand>
<AverageDemand>{rows}</AverageDemand></OntarioDemand></ForecastDemand></DocBody></Document>"""
            return xml.encode(), {"url": url, "Last-Modified": f"Fri, 20 Nov 2026 {modified} GMT"}

        with tempfile.TemporaryDirectory() as temporary:
            reports = reports_at(day, versions, Path(temporary), fetch)
            self.assertEqual([r["file"] for r in reports],
                             ["PUB_Adequacy3_20261120_v1.xml", "PUB_Adequacy3_20261121_v4.xml"])
            self.assertEqual([len(r["hours"]) for r in reports], [16, 8])

    def test_operator_rejects_late_report_and_only_scores_complete_windows(self):
        origin = origin_at(date(2026, 10, 8))
        next_origin = origin + 24 * HOUR
        archive = {"2026-10-08": [
            {"issued": iso(origin - HOUR), "last_modified": iso(origin),
             "hours": {iso(origin + step * HOUR): 10_000 + step for step in range(24)}}],
            "2026-10-09": [{"issued": iso(next_origin), "last_modified": iso(next_origin),
                            "hours": {iso(next_origin): 9_500}}]}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "archive.json"
            path.write_text(json.dumps(archive))
            values, mask, _ = operator_values(path, [origin, next_origin])
            self.assertEqual(mask.tolist(), [True, False])
            self.assertEqual(values[0].tolist(), list(range(10_000, 10_024)))
            archive["2026-10-09"][0]["last_modified"] = iso(next_origin + HOUR)
            path.write_text(json.dumps(archive))
            with self.assertRaisesRegex(ValueError, "ineligible"):
                operator_values(path, [origin, next_origin])

    def test_weather_gaps_require_declaration(self):
        start, end = date(2026, 10, 8), date(2026, 10, 9)
        with self.assertRaisesRegex(ValueError, "document the gap"):
            blocks({}, start, end, {}, purge=False, known_gaps=set())
        with self.assertRaisesRegex(ValueError, "no complete origins"):
            blocks({}, start, end, {}, purge=False, known_gaps={start})

    def test_block_interval_sign_and_minimum(self):
        actual = np.full((80, 24), 1_000.0)
        control, better = actual + 100, actual - 25
        self.assertIsNone(paired_interval(actual[:44], control[:44], better[:44]))
        interval = paired_interval(actual, control, better)
        self.assertEqual(interval["hourly_reduction_mw"], [75, 75])
        self.assertEqual(interval["peak_reduction_mw"], [75, 75])


if __name__ == "__main__":
    unittest.main()
