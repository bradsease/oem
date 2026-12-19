import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import State


@pytest.fixture(params=[False, True], ids=["no-frame-epoch", "frame-epoch"])
def frame_epoch_comparison_oems(request, comparison_oems):
    if not request.param:
        return comparison_oems
    messages = tuple(message.copy() for message in comparison_oems)
    for message in messages:
        for segment in message:
            segment.metadata["REF_FRAME_EPOCH"] = "2000-01-01T12:00:00"
    return messages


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


def test_construct_comparison(benchmark, frame_epoch_comparison_oems):
    """Measure compatible-segment matching and overlap construction."""
    origin, target = frame_epoch_comparison_oems
    benchmark(lambda: target - origin)


@pytest.mark.parametrize("segment_count", (1, 4, 10, 16, 50))
def test_construct_multisegment_comparison(benchmark, segment_count):
    """Measure pair matching for compatible OEMs with separate time spans."""
    start = Time("2025-01-01T00:00:00", scale="utc")
    segments = []
    for index in range(segment_count):
        states = [
            State(
                start + TimeDelta(seconds, format="sec"),
                "ICRF",
                "EARTH",
                [7000, 7.5 * seconds, 0],
                [0, 7.5, 0],
            )
            for seconds in (120 * index, 120 * index + 60)
        ]
        segments.extend(
            OrbitEphemerisMessage.from_states(
                states,
                object_name="TEST",
                object_id="2025-001A",
                originator="TEST",
                interpolation="LINEAR",
                interpolation_degree=1,
            ).segments
        )
    ephemeris = OrbitEphemerisMessage.from_segments(segments, originator="TEST")

    comparison = benchmark(lambda: ephemeris - ephemeris)
    assert len(comparison.segments) == segment_count


def test_sample_comparison(benchmark, frame_epoch_comparison_oems):
    """Measure comparison sampling plus RIC vector calculations."""
    origin, target = frame_epoch_comparison_oems
    comparison = target - origin

    def sample_all():
        return tuple(
            (state.position_ric, state.velocity_ric) for state in comparison.steps(600)
        )

    benchmark(sample_all)
