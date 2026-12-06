import numpy as np
import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.components import Covariance, State


def epoch(seconds):
    return Time(
        f"2024-01-01T00:{seconds // 60:02}:{seconds % 60:02}",
        scale="utc",
        precision=6,
    )


def make_message(covariance_seconds=(), usable=(60, 120), version="3.0"):
    return OrbitEphemerisMessage.from_states(
        [
            State(epoch(t), "EME2000", "EARTH", [7000, 7 * t, 0], [0, 7, 0])
            for t in (30, 60, 90, 120, 150)
        ],
        covariances=[
            Covariance(epoch(t), "EME2000", np.eye(6) * (index + 1))
            for index, t in enumerate(covariance_seconds)
        ],
        object_name="TEST",
        object_id="2024-001A",
        originator="TEST",
        interpolation="LINEAR",
        interpolation_degree=1,
        useable_start_time=epoch(usable[0]),
        useable_stop_time=epoch(usable[1]),
        ccsds_oem_vers=version,
    )


def assert_bounds(segment):
    epochs = [state.epoch for state in segment.states]
    epochs.extend(covariance.epoch for covariance in segment.covariances)
    assert segment.metadata["START_TIME"] == min(epochs)
    assert segment.metadata["STOP_TIME"] == max(epochs)


@pytest.mark.parametrize("target", ("message", "segment"))
@pytest.mark.parametrize("in_place", (False, True))
@pytest.mark.parametrize(
    "covariance_seconds",
    ((), (90,), (30,), (150,), (30, 150), (0, 180), (90, 180, 0, 60)),
)
def test_resample_bounds_include_all_retained_data(
    target, in_place, covariance_seconds
):
    message = make_message(covariance_seconds)
    original = message.copy()
    source = message if target == "message" else message.segments[0]

    result = source.resample(20, in_place=in_place)
    segment = result.segments[0] if target == "message" else result

    assert (result is source) == in_place
    assert_bounds(segment)
    assert segment.span == (epoch(60), epoch(120))
    assert [state.epoch for state in segment.states] == [
        epoch(t) for t in (60, 80, 100, 120)
    ]
    for state in segment.states:
        np.testing.assert_allclose(
            state.position, [7000, 7 * (state.epoch - epoch(0)).sec, 0]
        )
        np.testing.assert_allclose(state.velocity, [0, 7, 0])
    assert list(segment.covariances) == original.covariances
    for key in original.segments[0].metadata:
        if key not in ("START_TIME", "STOP_TIME"):
            assert segment.metadata[key] == original.segments[0].metadata[key]
    if not in_place:
        assert message == original


@pytest.mark.parametrize("usable", ((30, 120), (60, 150), (30, 150), (90, 90)))
def test_resample_bounds_for_one_sided_padding_and_single_epoch(usable):
    result = make_message(usable=usable).resample(20)

    assert_bounds(result.segments[0])
    assert result.span == (epoch(usable[0]), epoch(usable[1]))


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("compression", (None, "gzip", "bz2", "lzma"))
@pytest.mark.parametrize("in_place", (False, True))
@pytest.mark.parametrize("covariance_seconds", ((), (0, 180)))
def test_resample_bounds_round_trip(
    file_format, compression, in_place, covariance_seconds, tmp_path
):
    source = make_message(covariance_seconds)
    sampled = source.resample(20, in_place=in_place)
    path = tmp_path / "resampled.oem"
    sampled.save_as(path, file_format=file_format, compression=compression)

    reopened = OrbitEphemerisMessage.open(path)

    assert_bounds(reopened.segments[0])
    assert reopened.segments[0].metadata == sampled.segments[0].metadata
    assert reopened.covariances == sampled.covariances
    assert len(reopened.states) == len(sampled.states)
    for actual, expected in zip(reopened.states, sampled.states):
        assert actual.epoch.isclose(expected.epoch)
        np.testing.assert_allclose(actual.position, expected.position)
        np.testing.assert_allclose(actual.velocity, expected.velocity)


def test_resample_bounds_without_explicit_usable_times():
    message = OrbitEphemerisMessage.from_states(
        make_message().states,
        object_name="TEST",
        object_id="2024-001A",
        originator="TEST",
        interpolation="LINEAR",
        interpolation_degree=1,
    )

    result = message.resample(20)

    assert_bounds(result.segments[0])
    assert result.span == message.span
    assert "USEABLE_START_TIME" not in result.segments[0].metadata
    assert "USEABLE_STOP_TIME" not in result.segments[0].metadata


@pytest.mark.parametrize("version", ("1.0", "2.0", "3.0"))
def test_resample_bounds_preserves_version(version):
    result = make_message(version=version).resample(20)

    assert_bounds(result.segments[0])
    assert result.version == version
    assert result.segments[0].version == version
    assert result.segments[0].metadata.version == version


@pytest.mark.parametrize("in_place", (False, True))
def test_resample_bounds_updates_each_segment(in_place):
    message = OrbitEphemerisMessage.from_segments(
        [make_message(usable=usable).segments[0] for usable in ((30, 60), (120, 150))],
        originator="TEST",
    )

    result = message.resample(20, in_place=in_place)

    for segment in result:
        assert_bounds(segment)
    assert result.segments[0].span == (epoch(30), epoch(60))
    assert result.segments[1].span == (epoch(120), epoch(150))
