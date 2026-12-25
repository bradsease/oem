# Benchmark Suite

This directory contains repeatable `pytest-benchmark` measurements for the
library's public OEM workflows. Most benchmarks use the real-world fixtures
under `tests/samples/real` to cover LEO, MEO, and GEO inputs.

The RIC velocity benchmark uses synthetic state pairs to measure the paths with
no origin acceleration, in-plane acceleration, and normal acceleration.

The covariance parsing benchmark uses `tests/samples/v2_0/valid/sample02.oem`
to measure loading with two complete covariance matrices.

The XML parsing benchmark uses XML copies of the real-world fixtures, with
and without acceleration vectors. These copies are made before measurement.

The covariance serialization benchmark also uses the existing
`tests/samples/v2_0/valid/sample02.oem` fixture. It measures both `scientific` and
`fixed_cm` output in KVN and XML formats.

The copy benchmarks measure segment and OEM copies, plus non-in-place
resampling at a 120-second cadence. They also measure an OEM copy with covariance.

The construction benchmarks use synthetic segments with 10, 1,000, and 10,000
states. They measure complete `from_segments` and `from_states` calls, including
epoch-order validation. Input segments and State objects are built before
measurement.

Install the development dependencies, including the benchmark plugin:

```console
uv venv
uv pip install -e ".[test,tle]"
```

Run the suite without mixing it into correctness test output:

```console
uv run pytest benchmarks --benchmark-only
```

Save a run before an optimization, then run the second command after the
change. With no argument, `--benchmark-compare` uses the most recent saved run.
The name `baseline` labels the saved file. If you save other runs in between,
pass the original run number instead (for example, `--benchmark-compare=0001`
for `0001_baseline.json`).

```console
uv run pytest benchmarks --benchmark-only --benchmark-save baseline
uv run pytest benchmarks --benchmark-only --benchmark-compare
```

Benchmark results are sensitive to the Python version, dependency versions,
host CPU, and filesystem cache. Compare runs made in the same environment and
focus on a benchmark's relative change rather than its absolute timing.

## Coverage

| Module | Operation measured | Included work |
| --- | --- | --- |
| `test_parsing.py` | `OrbitEphemerisMessage.open` | File I/O, KVN/XML parsing, time conversion, validation, and object construction. |
| `test_sampling.py` | First, cached, and cross-window samples | Interpolator initialization, a cached local interpolation, and a full source-cadence scan that replaces local windows. |
| `test_traversal.py` | Source-state and stepped traversal | `State` object materialization and interpolated iteration at a 10-minute cadence. |
| `test_serialization.py` | `save_as` in KVN and XML | OEM formatting, serialization, and output write I/O. |
| `test_comparison.py` | Comparison construction and sampling | Compatible-segment matching, overlap detection, interpolation, and RIC calculations. |
| `test_copy.py` | Segment/OEM copies and non-in-place resampling | Copy construction, independent data storage, and resampling at a lower cadence. |
| `test_construction.py` | Programmatic OEM construction | Complete constructors, including epoch validation, with input data prepared outside measurement. |

Fixtures are parsed outside the measurement except in the parsing and
first-sample benchmarks, which deliberately include that work. Serialization
writes to pytest-managed temporary paths, so the benchmark does not alter
repository files.
