# Tests

Run from the repository root in a disposable build:

```bash
(
  set -e
  export PYTHONDONTWRITEBYTECODE=1
  verification_build="$(mktemp -d /tmp/mc-options-engine-build.XXXXXX)"
  trap 'rm -rf -- "$verification_build"' EXIT
  cmake -S . -B "$verification_build"
  cmake --build "$verification_build"
  ctest --test-dir "$verification_build" --output-on-failure
)
```

Disable bytecode caches for native Python checks too. Remove task-created scratch
files and raw logs; keep reproducible research artifacts separate.

Run `python3 tests/check_repository.py` to check local Markdown links and headings
and flag generated or ignored files in the index.

Catch2 covers the C++ engine, numerical boundaries and CLI parsing. CTest also
runs Python evaluation checks and end-to-end CLI workflows when Python is
available. Downloader tests use offline fixtures, never live provider access.
Stock calendars/price files and IESO report fixtures are shared in
`stock_fixtures.py` and `energy_fixtures.py`; keep assertions in the individual suites.

Optional model cases may skip without native dependencies. Exercise real fits
in the virtual environment:

```bash
.venv/bin/python -m pip install -r python/requirements-forecast.txt -r python/requirements-ml.txt
.venv/bin/python tests/test_classical_forecasts.py
.venv/bin/python tests/test_boosted_forecasts.py
```

Quantitative tests compare against analytical values or baselines. Leakage
tests change future data and check that earlier forecasts stay the same.

Run `python3 tests/test_energy_baselines.py` with just the standard library
and OS time-zone data to check the importer and seasonal baselines.

For all energy suites, including summer input and holdout checks:

```bash
.venv/bin/python -m pip install -r apps/energy/requirements.txt
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s tests -p 'test_energy*.py'
```

For direction, calibration and CNN tests, see the [model guides](../docs/README.md).
