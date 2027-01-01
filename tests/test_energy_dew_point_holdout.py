from datetime import timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "energy"))

import dew_point_holdout as holdout
from ieso import digest, iso
from test_energy_summer_inputs import inputs


class DewPointHoldoutTests(unittest.TestCase):
    def test_reservation_rejects_changed_criteria_and_late_registration(self):
        frozen = json.loads(holdout.RESERVATION.read_bytes())
        design = {key: value for key, value in frozen.items() if key != "reserved_at_utc"}
        with TemporaryDirectory() as folder, patch.object(holdout, "design", return_value=design):
            path = Path(folder) / "reservation.json"
            with patch.object(holdout, "RESERVATION", path):
                path.write_text(json.dumps(frozen))
                self.assertEqual(holdout.validate(None), design)
                for change in ({"criteria": {}}, {"reserved_at_utc": iso(holdout.summer.origin_at(holdout.WARMUP))}):
                    path.write_text(json.dumps(frozen | change))
                    with self.assertRaises(ValueError):
                        holdout.validate(None)

    def test_weather_requires_both_fields_and_pre_cutoff_receipt(self):
        day = holdout.WARMUP
        origin = holdout.summer.origin_at(day)
        records = json.loads(inputs(day)[0])
        for record in records:
            record["hourly_units"]["dew_point_2m"] = "°C"
            record["hourly"]["dew_point_2m"] = [12] * 24
        with TemporaryDirectory() as folder:
            path = Path(folder)
            raw = json.dumps(records).encode()
            (path / "raw").write_bytes(raw)
            receipt = {"url": holdout.weather_url(day), "sha256": digest(raw), "origin_utc": iso(origin),
                       "received_utc": iso(origin - timedelta(minutes=1))}
            (path / "receipt.json").write_text(json.dumps(receipt))
            self.assertEqual(holdout.verified_weather(path, day)[1].shape, (24, 8))
            receipt["received_utc"] = iso(origin)
            (path / "receipt.json").write_text(json.dumps(receipt))
            with self.assertRaises(ValueError):
                holdout.verified_weather(path, day)
            records[0]["hourly"]["dew_point_2m"][0] = None
            with self.assertRaises(ValueError):
                holdout.decode_weather(json.dumps(records), day)

    def test_retry_preserves_weather_after_demand_failure(self):
        day = holdout.WARMUP
        received = holdout.summer.origin_at(day) - timedelta(minutes=20)
        weather, demand, headers = inputs(day)
        records = json.loads(weather)
        for record in records:
            record["hourly_units"]["dew_point_2m"] = "°C"
            record["hourly"]["dew_point_2m"] = [12] * 24
        with TemporaryDirectory() as folder, patch.object(
                holdout.summer, "fetch_report", side_effect=[OSError("unavailable"), (demand, headers)]), \
                patch.object(holdout.summer, "fetch_weather", return_value=(json.dumps(records).encode(), {})) as fetch:
            archive = Path(folder)
            with self.assertRaises(OSError):
                holdout.capture(archive, lambda: received)
            result = holdout.capture(archive, lambda: received + timedelta(minutes=1))
            self.assertEqual(result["weather"]["received_utc"], iso(received))
            fetch.assert_called_once()

    def test_hot_count_and_large_misses_gate(self):
        actual = np.full((93, 24), 15000.)
        forecasts = {"four_city": actual + 500, "dew": actual + 450}
        hot = np.arange(93) < 19
        self.assertTrue(holdout.score_predictions(actual, forecasts, hot)["qualifies"])
        for count in (0, 18):
            result = holdout.score_predictions(actual, forecasts, np.arange(93) < count)
            self.assertFalse(result["qualifies"])
            self.assertIn("all", result["metrics"])
        forecasts["dew"][0, 0] = 16001
        self.assertFalse(holdout.score_predictions(actual, forecasts, hot)["qualifies"])


if __name__ == "__main__":
    unittest.main()
