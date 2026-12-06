import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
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


@pytest.mark.parametrize("segment_count", [1, 4, 16])
def test_construct_multisegment_comparison(benchmark, segment_count):
    """Measure pair matching for compatible, separated segments."""
    segments = []
    for index in range(segment_count):
        states = [
            State(
                Time(f"2025-01-01T00:{2 * index:02d}:{second:02d}", scale="utc"),
                "ICRF",
                "EARTH",
                [7000, 7.5 * second, 0],
                [0, 7.5, 0],
            )
            for second in (0, 30)
        ]
        segments.extend(
            OrbitEphemerisMessage.from_states(
                states, object_name="TEST", object_id="2025-001A", originator="TEST"
            ).segments
        )
    message = OrbitEphemerisMessage.from_segments(segments, originator="TEST")

    comparison = benchmark(lambda: message - message)

    assert len(comparison.segments) == segment_count


def test_sample_comparison(benchmark, comparison_oems):
    """Measure comparison sampling plus RIC vector calculations."""
    origin, target = comparison_oems
    comparison = target - origin

    def sample_all():
        return tuple(
            (state.position_ric, state.velocity_ric) for state in comparison.steps(600)
        )

    benchmark(sample_all)
