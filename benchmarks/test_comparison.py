import pytest
from astropy.time import Time

from oem.components import State


@pytest.mark.parametrize("normal_acceleration", [None, 0.0, 1e-3])
def test_velocity_ric(benchmark, normal_acceleration):
    """Measure RIC velocity with and without origin acceleration."""
    epoch = Time("2025-01-01T00:00:00", scale="utc")
    acceleration = (
        None if normal_acceleration is None else [-0.008, 0, normal_acceleration]
    )
    origin = State(epoch, "EME2000", "EARTH", [7000, 0, 0], [0, 7.5, 0], acceleration)
    target = State(epoch, "EME2000", "EARTH", [7001, 2, 3], [0.001, 7.502, 0.003])
    comparison = target - origin

    benchmark(lambda: comparison.velocity_ric)


def test_construct_comparison(benchmark, comparison_oems):
    """Measure compatible-segment matching and overlap construction."""
    origin, target = comparison_oems
    benchmark(lambda: target - origin)


def test_sample_comparison(benchmark, comparison_oems):
    """Measure comparison sampling plus RIC vector calculations."""
    origin, target = comparison_oems
    comparison = target - origin

    def sample_all():
        return tuple(
            (state.position_ric, state.velocity_ric) for state in comparison.steps(600)
        )

    benchmark(sample_all)
