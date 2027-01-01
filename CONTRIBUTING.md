# Contributing to Blackout

Blackout welcomes small reproducible cases, particularly ones in which a claimed improvement disappears, a budget is counted incorrectly, or an unfamiliar circuit fails to compile. Use [GitHub issues](https://github.com/nazeeh111/Blackout/issues) for a minimal example with expected and observed behavior. Keep tokens, job IDs, account paths and private device data out of examples.

## Development

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
python -B -m unittest discover -s tests
ruff check src tests scripts benchmarks examples
python -ISB scripts/check_replay.py results/replay.json
python -ISB scripts/check_results.py
python -ISB scripts/check_studies.py
python -ISB scripts/check_frontier.py
python -ISB scripts/check_gates.py
python -ISB scripts/check_matched.py
python -ISB scripts/adaptive_plot.py
~~~

Install the optional SDKs with `python -m pip install -e '.[all,dev]'`. Use `BLACKOUT_SDK_TESTS=required python -m unittest discover -s tests -p test_adapters.py` to make missing extras an error.

The core library should remain offline and NumPy-only. Add a small regression that fails on the previous behavior and at least one independent cross-check for new mathematical bounds. Include the conditions under which a statement can fail. Count calibration, erasures and held-out measurements in all comparative results. Preserve prior observations separately from simulations and external returns. No credentials or live QPU calls belong in CI.

A first review can use the [five-minute example](examples/offline.py), [verification guide](docs/verification.md) and [experiments](docs/experiments.md). New record adapters should include a documented source, permission to redistribute any fixture, a stable source identifier and a way to check totals. Publish derived statistics only when appropriate. Prior releases remain available through Git history.
