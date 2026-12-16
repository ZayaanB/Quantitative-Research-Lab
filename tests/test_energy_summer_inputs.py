from datetime import date, timedelta
from email.utils import format_datetime
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps" / "energy"))

from ieso import HOUR, load_reports
from summer_inputs import CutoffPassed, SITES, capture, export, origin_at, weather_url


DAY = date(2027, 5, 15)


def inputs(day):
    origin = origin_at(day)
    targets = [(origin + hour * HOUR).strftime("%Y-%m-%dT%H:%M") for hour in range(24)]
    weather = json.dumps([
        {"latitude": latitude, "longitude": longitude, "utc_offset_seconds": 0,
         "hourly_units": {"temperature_2m": "°C"},
         "hourly": {"time": targets, "temperature_2m": [20 + index] * 24}}
        for index, (latitude, longitude) in enumerate(SITES.values())
    ]).encode()
    demand = ("Date,Hour,Market Demand,Ontario Demand\n" + "".join(
        f"{day-timedelta(days=lag)},{hour},10100,10000\n"
        for lag in range(15, 0, -1) for hour in range(1, 25)
    )).encode()
    original = origin - timedelta(minutes=28)
    return weather, demand, {"Last-Modified": format_datetime(original, usegmt=True)}


class SummerInputTests(unittest.TestCase):
    def save(self, archive, day):
        hour = origin_at(day) - timedelta(minutes=20)
        weather, demand, headers = inputs(day)
        return capture(archive, clock=lambda: hour, get_weather=lambda _: (weather, {}),
                       get_demand=lambda _: (demand, headers))

    def test_bundle_has_all_lags_labels_and_four_weather_sites(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "raw"
            for index in range(3):
                self.save(archive, DAY + timedelta(days=index))
            self.assertEqual(self.save(archive, DAY)["weather"]["url"], weather_url(DAY))
            (archive / (DAY + timedelta(days=2)).isoformat() / "weather").rename(root / "unused-weather")
            bundle = root / "bundle"
            result = export(archive, bundle, DAY, DAY + timedelta(days=1))
            self.assertEqual((result["forecast_hours"], result["demand_hours"]), (24, 360))
            observed, _ = load_reports([bundle / "demand.csv"])
            self.assertIn(origin_at(DAY) - 336 * HOUR, observed)
            self.assertIn(origin_at(DAY) + 23 * HOUR, observed)
            self.assertEqual(observed[origin_at(DAY)].demand_mw, 10000)
            self.assertEqual((bundle / "weather.csv").read_text().count("availability=recorded_receipt"), 24)

    def test_rejects_partial_capture_crossing_cutoff(self):
        origin = origin_at(DAY)
        weather, demand, headers = inputs(DAY)
        times = iter([origin - timedelta(minutes=20), origin - timedelta(minutes=20), origin])
        with TemporaryDirectory() as temporary:
            archive = Path(temporary)
            with self.assertRaises(CutoffPassed):
                capture(archive, clock=lambda: next(times), get_weather=lambda _: (weather, {}),
                        get_demand=lambda _: (demand, headers))
            daily = archive / DAY.isoformat()
            self.assertTrue((daily / "demand" / "receipt.json").is_file())
            self.assertFalse((daily / "weather").exists())

    def test_export_rejects_a_tampered_vintage_and_missing_day(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "raw"
            self.save(archive, DAY)
            with self.assertRaises(FileNotFoundError):
                export(archive, root / "bundle", DAY, DAY + timedelta(days=1))
            weather = archive / DAY.isoformat() / "weather" / "raw"
            weather.write_bytes(weather.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.save(archive, DAY)
            self.assertFalse((root / "bundle").exists())

    def test_preserves_weather_when_demand_fetch_fails(self):
        hour = origin_at(DAY) - timedelta(minutes=20)
        weather, demand, headers = inputs(DAY)
        get_weather = Mock(return_value=(weather, {}))
        get_demand = Mock(side_effect=[OSError("provider unavailable"), (demand, headers)])
        with TemporaryDirectory() as temporary:
            archive = Path(temporary)
            with self.assertRaisesRegex(OSError, "provider unavailable"):
                capture(archive, clock=lambda: hour, get_weather=get_weather, get_demand=get_demand)
            self.assertTrue((archive / DAY.isoformat() / "weather" / "receipt.json").is_file())
            self.assertFalse((archive / DAY.isoformat() / "demand").exists())
            receipts = capture(archive, clock=lambda: hour, get_weather=get_weather, get_demand=get_demand)
            self.assertEqual(set(receipts), {"weather", "demand"})
            self.assertEqual(get_weather.call_count, 1)
            self.assertEqual(get_demand.call_count, 2)


if __name__ == "__main__":
    unittest.main()
