import warnings

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import Covariance, State


def _message(method="LAGRANGE", single=False, **fields):
    epochs = Time(["2026-01-01T00:00:00", "2026-01-01T00:01:00"], scale="utc")
    states = [
        State(epoch, "EME2000", "EARTH", [7000, y, 0], [0, 7.5, 0])
        for epoch, y in zip(epochs, (0, 450))
    ]
    fields.setdefault("start_time", "2025-12-31T23:59:00")
    fields.setdefault("stop_time", "2026-01-01T00:02:00")
    return OrbitEphemerisMessage.from_states(
        states[:1] if single else states,
        object_name="TEST",
        object_id="2026-001A",
        originator="TEST",
        interpolation=method,
        interpolation_degree=1,
        **fields,
    )


@pytest.mark.parametrize("method", ("LINEAR", "LAGRANGE", "HERMITE"))
@pytest.mark.parametrize("offset", (-30, 90))
@pytest.mark.parametrize("direct_segment", (False, True))
@pytest.mark.parametrize("explicit_usable", (False, True))
def test_sampling_warns_on_extrapolation(
    method, offset, direct_segment, explicit_usable
):
    fields = (
        {
            "useable_start_time": "2025-12-31T23:59:00",
            "useable_stop_time": "2026-01-01T00:02:00",
        }
        if explicit_usable
        else {}
    )
    message = _message(method, **fields)
    segment = message.segments[0]
    first, last = message.states
    epoch = first.epoch + TimeDelta(offset, format="sec")
    sample = segment if direct_segment else message
    # Warm the local interpolation cache before the extrapolated request.
    sample(first.epoch)
    assert epoch in sample
    assert sample.span == (
        segment.metadata.useable_start_time,
        segment.metadata.useable_stop_time,
    )

    with pytest.warns(RuntimeWarning, match="Extrapolating state") as caught:
        state = sample(epoch)

    assert len(caught) == 1
    warning = str(caught[0].message)
    for instant in (epoch, first.epoch, last.epoch):
        assert str(instant) in warning
    np.testing.assert_allclose(state.position, [7000, 7.5 * offset, 0])
    np.testing.assert_allclose(state.velocity, [0, 7.5, 0])
    assert len(message.states) == 2


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_reading_and_membership_do_not_warn(tmp_path, file_format):
    path = tmp_path / "extrapolation.oem"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        source = _message()
        source.save_as(path, file_format=file_format)
        message = OrbitEphemerisMessage.open(path)
        copied = message.copy()
        epoch = Time("2026-01-01T00:01:30", scale="utc")
        assert epoch in message
        assert copied == message == source
        assert message.span == source.span

    with pytest.warns(RuntimeWarning, match="Extrapolating state"):
        state = message(epoch)
    np.testing.assert_allclose(state.position, [7000, 675, 0])


@pytest.mark.parametrize("offsets", ((-180, -120), (120, 180)))
def test_nonoverlapping_usable_range_warns_only_on_sampling(offsets):
    reference = Time("2026-01-01T00:00:00", scale="utc")
    start, stop = (reference + TimeDelta(offset, format="sec") for offset in offsets)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        message = _message(start_time=start, stop_time=stop)
        epoch = start + (stop - start) / 2
        assert epoch in message
    with pytest.warns(RuntimeWarning, match="Extrapolating state"):
        state = message(epoch)
    np.testing.assert_allclose(state.position, [7000, 7.5 * sum(offsets) / 2, 0])


@pytest.mark.parametrize("direct_segment", (False, True))
@pytest.mark.parametrize("operation", ("steps", "resample", "resample_in_place"))
def test_bulk_sampling_warns_on_extrapolation(direct_segment, operation):
    message = _message()
    sample = message.segments[0] if direct_segment else message
    with pytest.warns(RuntimeWarning, match="Extrapolating state") as caught:
        if operation == "steps":
            states = list(sample.steps(100))
        else:
            result = sample.resample(100, in_place=operation == "resample_in_place")
            states = list(result.states)

    assert len(caught) == 2
    np.testing.assert_allclose(
        [state.position for state in states],
        [[7000, -450, 0], [7000, 300, 0], [7000, 900, 0]],
    )
    assert states[0].epoch == sample.span[0]
    assert states[-1].epoch == sample.span[1]


@pytest.mark.parametrize("with_covariance", (False, True))
def test_interpolation_and_boundaries_do_not_warn(with_covariance):
    fields = {
        "useable_start_time": "2026-01-01T00:00:00",
        "useable_stop_time": "2026-01-01T00:01:00",
    }
    if with_covariance:
        fields["covariances"] = [
            Covariance(Time(epoch, scale="utc"), "EME2000", np.eye(6))
            for epoch in ("2025-12-31T23:59:00", "2026-01-01T00:02:00")
        ]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        message = _message(**fields)
        segment = message.segments[0]
        for epoch in (
            message.states[0].epoch,
            Time("2026-01-01T00:00:30", scale="utc"),
            message.states[-1].epoch,
        ):
            message(epoch)
            segment(epoch)
        list(message.steps(40))
        message.resample(40)
        segment.resample(40, in_place=True)


@pytest.mark.parametrize("offset", (-30, -1e-6, 1e-6, 30))
def test_single_state_extrapolation_warns(offset):
    message = _message(single=True)
    original = message.states[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert message(original.epoch) == original
    with pytest.warns(RuntimeWarning, match="Extrapolating state"):
        state = message(original.epoch + TimeDelta(offset, format="sec"))
    np.testing.assert_allclose(state.position, original.position)


@pytest.mark.parametrize("index,direction", ((0, -1), (-1, 1)))
def test_boundary_roundoff_does_not_warn(index, direction):
    message = _message()
    boundary = message.states[index].epoch
    epoch = boundary + TimeDelta(direction * 1e-11, format="sec")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        message(epoch)


def test_comparison_warns_on_extrapolation():
    message = _message()
    comparison = message - message
    with pytest.warns(RuntimeWarning, match="Extrapolating state") as caught:
        difference = comparison(Time("2026-01-01T00:01:30", scale="utc"))
    assert len(caught) == 2
    assert difference.range == 0


def test_extrapolation_warning_can_be_an_error():
    message = _message()
    epoch = Time("2026-01-01T00:01:30", scale="utc")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeWarning, match="Extrapolating state"):
            message(epoch)


def test_sampling_outside_metadata_still_raises_without_warning():
    message = _message()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="not contained"):
            message(Time("2026-01-01T00:03:00", scale="utc"))
