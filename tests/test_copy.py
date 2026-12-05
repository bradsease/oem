import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import Covariance, State


def _check_epoch_copy(source, copied):
    assert copied == source
    assert copied.scale == source.scale
    assert copied.format == source.format
    assert copied.precision == source.precision
    before = source.copy()
    copied[()] = before + TimeDelta(1, format="sec")
    assert source == before
    source[()] = before + TimeDelta(2, format="sec")
    assert abs((copied - before).sec - 1) < 1e-9
    source[()] = before
    copied[()] = before


@pytest.mark.parametrize("scale", ("utc", "tai", "local"))
@pytest.mark.parametrize("has_accel", (False, True))
def test_state_copy_is_independent(scale, has_accel):
    source = State(
        Time("2024-01-01T00:00:00.123456789", scale=scale, precision=9),
        "EME2000",
        "EARTH",
        [7000, 0, 0],
        [0, 7.5, 0],
        [0, 0, 0] if has_accel else None,
        version="2.0",
    )
    copied = source.copy()

    assert copied == source
    assert copied.version == source.version
    _check_epoch_copy(source.epoch, copied.epoch)
    for name in ("position", "velocity", "acceleration"):
        original = getattr(source, name)
        candidate = getattr(copied, name)
        if original is not None:
            assert not np.shares_memory(original, candidate)
            before = original.copy()
            candidate[0] += 1
            np.testing.assert_array_equal(original, before)


@pytest.mark.parametrize("scale", ("utc", "tai", "local"))
def test_covariance_copy_is_independent(scale):
    source = Covariance(
        Time("2024-01-01T00:00:00.123456789", scale=scale, precision=9),
        "EME2000",
        np.eye(6),
        version="2.0",
    )
    copied = source.copy()

    assert copied == source
    assert copied.version == source.version
    _check_epoch_copy(source.epoch, copied.epoch)
    assert not np.shares_memory(source.matrix, copied.matrix)
    copied.matrix[0, 0] = 2
    assert source.matrix[0, 0] == 1


@pytest.mark.parametrize("file_format", (None, "kvn", "xml"))
@pytest.mark.parametrize("level", ("segment", "message"))
@pytest.mark.parametrize(
    ("version", "has_accel", "has_covariance"),
    (
        ("1.0", False, False),
        ("2.0", False, False),
        ("2.0", True, True),
        ("3.0", False, True),
        ("3.0", True, False),
    ),
)
def test_container_copy_has_independent_epochs(
    tmp_path, file_format, level, version, has_accel, has_covariance
):
    segments = []
    for minute in (0, 2):
        epochs = Time(
            [f"2024-01-01T00:0{minute}:00", f"2024-01-01T00:0{minute + 1}:00"],
            scale="utc",
            precision=6,
        )
        states = [
            State(
                epoch,
                "EME2000",
                "EARTH",
                [7000, index * 450, 0],
                [0, 7.5, 0],
                [0, 0, 0] if has_accel else None,
                version=version,
            )
            for index, epoch in enumerate(epochs)
        ]
        covariances = (
            [Covariance(epoch, "EME2000", np.eye(6)) for epoch in epochs]
            if has_covariance
            else None
        )
        segment = OrbitEphemerisMessage.from_states(
            states,
            covariances=covariances,
            object_name="COPY TEST",
            object_id="2024-001A",
            originator="TEST",
            ccsds_oem_vers=version,
            interpolation="LINEAR",
            interpolation_degree=1,
        ).segments[0]
        segments.append(segment)
    source = OrbitEphemerisMessage.from_segments(segments, originator="TEST")
    if file_format:
        path = tmp_path / f"source.{file_format}"
        source.save_as(path, file_format=file_format)
        source = OrbitEphemerisMessage.open(path)
    if level == "segment":
        source = source.segments[0]

    source_segments = [source] if level == "segment" else source.segments
    # A copied segment must not share the source's initialized interpolator.
    for segment in source_segments:
        segment(segment.useable_start_time)
    copied = source.copy()
    assert copied == source
    copied_segments = [copied] if level == "segment" else copied.segments

    for original, candidate in zip(source_segments, copied_segments):
        assert candidate._interpolator is None
        assert candidate.metadata == original.metadata
        for name in ("states", "covariances"):
            for source_item, copied_item in zip(
                getattr(original, name), getattr(candidate, name)
            ):
                _check_epoch_copy(source_item.epoch, copied_item.epoch)
