import warnings

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import State
from oem.tle import tle_to_oem
from oem.tools import format_epoch

from .test_tle import SAMPLE_TLE


@pytest.mark.parametrize("file_format", (None, "kvn", "xml"))
def test_computed_boundaries_are_sampleable(tmp_path, file_format):
    start = Time("2026-06-01T00:00:00", scale="utc")
    stop = start + TimeDelta(300, format="sec")
    states = [
        State(start, "EME2000", "EARTH", [7000, 0, 0], [0, 7, 0]),
        State(stop, "EME2000", "EARTH", [7000, 2100, 0], [0, 7, 0]),
    ]
    message = OrbitEphemerisMessage.from_states(
        states,
        object_name="TEST",
        object_id="2026-001A",
        originator="TEST",
        interpolation="LINEAR",
        interpolation_degree=1,
    )
    if file_format is not None:
        path = tmp_path / f"computed.{file_format}"
        message.save_as(path, file_format=file_format)
        message = OrbitEphemerisMessage.open(path)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for target in (message, message.segments[0]):
            for expected, direction in zip(states, (-1, 1)):
                for epoch in (
                    expected.epoch,
                    expected.epoch + TimeDelta(direction * 2e-11, format="sec"),
                ):
                    assert epoch in target
                    actual = target(epoch)
                    assert actual.epoch == epoch
                    np.testing.assert_allclose(
                        actual.position, expected.position, rtol=0, atol=1e-9
                    )
                    np.testing.assert_allclose(actual.velocity, expected.velocity)

                outside = expected.epoch + TimeDelta(direction * 1e-9, format="sec")
                assert outside not in target
                with pytest.raises(ValueError, match="not contained"):
                    target(outside)


@pytest.fixture(
    params=(
        ("2024-01-01T00:10:00", "2024-01-01T00:12:00", 30, 5),
        ("2019-12-09T16:39:00", "2019-12-09T18:39:00", 120, 61),
    )
)
def endpoint_message(request):
    start_text, stop_text, step, count = request.param
    start = Time(start_text, scale="utc", precision=6)
    stop = Time(stop_text, scale="utc", precision=6)
    message = OrbitEphemerisMessage.from_states(
        [
            State(
                epoch,
                "EME2000",
                "EARTH",
                [7000, 7.5 * (epoch - start).sec, 0],
                [0, 7.5, 0],
            )
            for epoch in (start, stop)
        ],
        object_name="TEST",
        object_id="2024-001A",
        originator="TEST",
        interpolation="LINEAR",
        interpolation_degree=1,
    )
    return message, step, count


def assert_unique_epochs(states, span, count):
    epochs = [state.epoch for state in states]
    formatted = [format_epoch(epoch) for epoch in epochs]
    assert len(epochs) == count
    assert epochs[0] == span[0]
    assert epochs[-1] == span[1]
    assert all(left < right for left, right in zip(epochs, epochs[1:]))
    assert len(set(formatted)) == count
    return formatted


@pytest.mark.parametrize("in_place", (False, True))
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_resample_round_trip_has_unique_stop(
    endpoint_message, in_place, file_format, tmp_path
):
    message, step, count = endpoint_message
    span = message.span

    sampled = message.resample(step, in_place=in_place)
    expected_epochs = assert_unique_epochs(sampled.states, span, count)
    path = tmp_path / f"resampled.{file_format}"
    sampled.save_as(path, file_format=file_format)
    reopened = OrbitEphemerisMessage.open(path)

    assert assert_unique_epochs(reopened.states, span, count) == expected_epochs
    for actual, expected in zip(reopened.states, sampled.states):
        np.testing.assert_allclose(actual.position, expected.position)
        np.testing.assert_allclose(actual.velocity, expected.velocity)


@pytest.mark.parametrize(
    "operation", ("message", "segment", "compare", "segment_compare")
)
def test_steps_have_unique_stop(endpoint_message, operation):
    message, step, count = endpoint_message
    segment = message.segments[0]
    target = {
        "message": message,
        "segment": segment,
        "compare": message - message,
        "segment_compare": segment - segment,
    }[operation]

    assert_unique_epochs(list(target.steps(step)), message.span, count)


def test_tle_generation_has_unique_stop():
    start = Time("2019-12-09T16:39:00", scale="utc", precision=6)
    stop = Time("2019-12-09T18:39:00", scale="utc", precision=6)

    message = tle_to_oem(SAMPLE_TLE, start, stop, 120, frame="TEME")

    assert_unique_epochs(message.states, (start, stop), 61)
