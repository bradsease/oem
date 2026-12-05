from pathlib import Path

from oem import OrbitEphemerisMessage


def test_segment_copy(benchmark, real_oem):
    benchmark(real_oem.segments[0].copy)


def test_message_copy(benchmark, real_oem):
    benchmark(real_oem.copy)


def test_resample_copy(benchmark, real_oem):
    """Include copy costs in non-in-place resampling at a lower cadence."""
    benchmark(real_oem.resample, 120)


def test_message_copy_with_covariance(benchmark):
    path = Path(__file__).parents[1] / "tests/samples/v2_0/valid/sample02.oem"
    oem = OrbitEphemerisMessage.open(path)
    assert oem.covariances

    benchmark(oem.copy)
