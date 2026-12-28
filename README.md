# Monte Carlo Options Engine

C++20 option pricing and Greeks, with Python stock research and a separate
Ontario electricity-demand forecasting tool. Everything runs locally on CPU;
you supply market assumptions or historical data files.

## Project parts

| Part | What it does | Guide |
| --- | --- | --- |
| Pricing and Greeks | Black-Scholes and Monte Carlo European call/put values, arithmetic Asian calls, and European Delta/Gamma/Vega | [CLI](docs/cli.md#pricing-and-greeks) |
| Stock scenarios | Historical GBM price distributions and walk-forward baseline comparisons | [Forecast workflow](docs/forecast-workflow.md) |
| Stock prediction | Regression and direction models, pooled training, calibration and experimental CNN | [Prediction README](apps/prediction/README.md) |
| Energy forecasting | Ontario hourly demand and peak forecasts, benchmarked against IESO | [Energy guide](apps/energy/README.md) |

Pricing uses risk-neutral assumptions and takes its inputs separately from the
forecast experiments. See [current research results](docs/roadmap.md).

## Build and run

Use CMake 3.20+ and a C++20 compiler on Linux or macOS. CMake downloads Catch2
if it is not installed. Run from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/mcprice price --type call --antithetic --greeks
./build/mcprice forecast --csv examples/sample_prices.csv --horizon-days 20
```

The example history is synthetic. Install optional Python dependencies in
`.venv` using the component guides.

## Repository layout

| Location | Contents |
| --- | --- |
| `include/mc/` | Public C++ types and interfaces |
| `src/` | Pricing, Greeks, models, statistics, forecasting and CLI implementation |
| `python/` | Shared stock experiments, downloads, evaluation and plotting |
| [apps/demo/](apps/demo/README.md) | Local research dashboard |
| `apps/prediction/` | Stock-prediction setup README |
| `apps/energy/` | Independent demand-forecasting code and README |
| [docs/](docs/README.md) | CLI, calculations, models, architecture and research guides |
| [tests/](tests/README.md) | C++/Python regression tests and verification commands |
| `examples/` | Synthetic fixtures and manifest templates |
| `benchmarks/` | Performance and numerical experiments |
| [results/](results/README.md) | Benchmark CSVs, summaries and reproducibility metadata |
| `Notes-dont-commit/` | Ignored private datasets, saved models and research outputs |
| `.github/workflows/` | Continuous integration |

See the [documentation index](docs/README.md) and
[contributor guide](AGENTS.md).
