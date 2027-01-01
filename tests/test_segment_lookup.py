import warnings

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage

from .test_compare import _linear_ephemeris


@pytest.fixture
def lookup_message():
    start = Time("2026-06-01T00:00:00", scale="utc")
    segments = [
        _linear_ephemeris(start, (bounds,), position_offset=(index, 0, 0)).segments[0]
        for index, bounds in enumerate(((0, 60), (60,), (60, 120), (180, 240)))
    ]
    return OrbitEphemerisMessage.from_segments(segments, originator="TEST")


@pytest.mark.parametrize("comparison", (None, "forward", "reverse"))
def test_lookup_matches_first_containing_segment(lookup_message, comparison):
    target = lookup_message
    if comparison is not None:
        continuous = _linear_ephemeris(
            Time("2026-06-01T00:00:00", scale="utc"),
            ((0, 240),),
            position_offset=(10, 0, 0),
        )
        target = (
            continuous - lookup_message
            if comparison == "forward"
            else lookup_message - continuous
        )
    epochs = list(
        Time("2026-06-01T00:00:00", scale="utc")
        + TimeDelta((-1, 0, 30, 60, 90, 120, 150, 180, 210, 240, 241), format="sec")
    )
    for segment in target:
        for boundary in segment.span:
            epochs.extend(
                boundary + TimeDelta(offset, format="sec")
                for offset in (-1e-9, -2e-11, 0, 2e-11, 1e-9)
            )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for epoch in epochs:
            expected = next((segment for segment in target if epoch in segment), None)
            assert (epoch in target) == (expected is not None)
            if expected is None:
                with pytest.raises(ValueError, match="not contained"):
                    target(epoch)
            else:
                actual = target(epoch)
                expected_state = expected(epoch)
                assert actual.epoch == epoch
                np.testing.assert_array_equal(actual.position, expected_state.position)
                np.testing.assert_array_equal(actual.velocity, expected_state.velocity)


def test_lookup_reads_changed_metadata(lookup_message):
    target = lookup_message
    epoch = Time("2026-06-01T00:03:30", scale="utc")
    assert epoch in target
    target.segments[-1].metadata["USEABLE_STOP_TIME"] = "2026-06-01T00:03:00"
    assert epoch not in target
    with pytest.raises(ValueError, match="not contained"):
        target(epoch)
