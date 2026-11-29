from pathlib import Path

from oem import OrbitEphemerisMessage


def test_open_kvn(benchmark, real_oem_path):
    """Measure file I/O, KVN parsing, time conversion, and OEM construction."""
    benchmark(OrbitEphemerisMessage.open, real_oem_path)


def test_open_kvn_with_covariance(benchmark):
    """Measure KVN loading with two complete covariance matrices."""
    source = (
        Path(__file__).parents[1]
        / "tests"
        / "samples"
        / "v2_0"
        / "valid"
        / "sample02.oem"
    )
    benchmark(OrbitEphemerisMessage.open, source)
