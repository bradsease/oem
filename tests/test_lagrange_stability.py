from decimal import Decimal, localcontext

import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import State
from oem.interp import lagrange


@pytest.fixture(
    params=(
        "uniform-5",
        "irregular-5",
        "reversed-irregular-5",
        "uniform-7",
        "uniform-21",
        "irregular-7",
    )
)
def lagrange_message(request):
    if request.param == "irregular-5":
        offsets = [0, 3600, 3601, 3602, 3603, 3604]
        degree = 5
    elif request.param == "reversed-irregular-5":
        offsets = [0, 1, 2, 3, 4, 3604]
        degree = 5
    elif request.param == "irregular-7":
        offsets = [0, *range(14400, 14407)]
        degree = 7
    else:
        degree = int(request.param.split("-")[1])
        offsets = range(0, (degree + 1) * 900, 900)

    def create(has_accel):
        omega = 2 * np.pi / 5400
        states = []
        for seconds in offsets:
            hours, remainder = divmod(seconds, 3600)
            minutes, second = divmod(remainder, 60)
            epoch = Time(
                f"2025-01-01T{hours:02d}:{minutes:02d}:{second:02d}",
                scale="utc",
                precision=6,
            )
            position = 7000 * np.array(
                [
                    np.cos(omega * seconds),
                    np.sin(omega * seconds),
                    0.25 * np.cos(omega * seconds),
                ]
            )
            velocity = (
                7000
                * omega
                * np.array(
                    [
                        -np.sin(omega * seconds),
                        np.cos(omega * seconds),
                        -0.25 * np.sin(omega * seconds),
                    ]
                )
            )
            if degree == 5:
                origin = Time("2025-01-01T00:00:00", scale="utc")
                elapsed = float((epoch - origin).sec)
                position = np.array([7000, 7.5 * elapsed, 0])
                velocity = np.array([0, 7.5, 0])
            states.append(
                State(
                    epoch,
                    "EME2000",
                    "EARTH",
                    position,
                    velocity,
                    acceleration=-(omega**2) * position if has_accel else None,
                )
            )
        interpolation = (
            {}
            if degree == 5
            else dict(interpolation="LAGRANGE", interpolation_degree=degree)
        )
        return OrbitEphemerisMessage.from_states(
            states,
            object_name="SYNTHETIC",
            object_id="2025-001A",
            originator="TEST",
            **interpolation,
        )

    return create


@pytest.fixture(params=(False, True))
def stable_source(request, lagrange_message):
    return lagrange_message(request.param)


@pytest.fixture(params=("memory", "kvn", "xml"))
def stored_source(request, stable_source, tmp_path):
    if request.param == "memory":
        return stable_source
    path = tmp_path / f"source.{request.param}"
    stable_source.save_as(path, file_format=request.param)
    return OrbitEphemerisMessage.open(path)


def _state_vector(state):
    parts = [state.position, state.velocity]
    if state.has_accel:
        parts.append(state.acceleration)
    return np.concatenate(parts)


def _reference(source, epoch):
    """Evaluate the same input doubles with an independent 80-digit formula."""
    states = source.states
    origin = states[0].epoch
    with localcontext() as context:
        context.prec = 80
        nodes = [
            Decimal.from_float(float((state.epoch - origin).sec)) for state in states
        ]
        query = Decimal.from_float(float((epoch - origin).sec))
        values = np.array([_state_vector(state) for state in states])
        result = [Decimal(0)] * values.shape[1]
        for index, node in enumerate(nodes):
            basis = Decimal(1)
            for other_index, other in enumerate(nodes):
                if index != other_index:
                    basis *= (query - other) / (node - other)
            for axis, value in enumerate(values[index]):
                result[axis] += basis * Decimal.from_float(float(value))
        return np.array([float(value) for value in result])


def test_lagrange_reproduces_all_stored_states(stored_source):
    segment = stored_source.segments[0]
    for state in stored_source.states:
        for actual in (stored_source(state.epoch), segment(state.epoch)):
            np.testing.assert_array_equal(_state_vector(actual), _state_vector(state))


def test_lagrange_off_grid_matches_high_precision_reference(stored_source):
    epochs = [state.epoch for state in stored_source.states]
    queries = [
        epochs[-1] - TimeDelta(before_stop, format="sec")
        for before_stop in (0.01, 0.5, 0.99)
    ]
    # Include the long gaps, where barycentric sums can nearly cancel.
    queries.extend(
        first + (second - first) / 2 for first, second in zip(epochs, epochs[1:])
    )
    queries.extend(
        first + (second - first) * fraction
        for first, second in zip(epochs, epochs[1:])
        if (second - first).sec > 1000
        for fraction in (0.25, 0.75)
    )
    for epoch in queries:
        expected = _reference(stored_source, epoch)
        for actual in (stored_source(epoch), stored_source.segments[0](epoch)):
            # Small components can lose relative accuracy through cancellation.
            np.testing.assert_allclose(
                _state_vector(actual),
                expected,
                rtol=2e-11,
                atol=2e-9,
                err_msg=f"Sampling {epoch.isot}",
            )


@pytest.mark.parametrize("in_place", (False, True))
@pytest.mark.parametrize("use_segment", (False, True))
@pytest.mark.parametrize("wide_gap", (False, True))
def test_lagrange_steps_and_resample(stored_source, in_place, use_segment, wide_gap):
    source = stored_source.segments[0] if use_segment else stored_source
    duration = float((source.span[1] - source.span[0]).sec)
    step = duration / 4 if wide_gap else duration - 0.5
    stepped = list(source.steps(step))
    expected = [_reference(stored_source, state.epoch) for state in stepped]
    assert len(stepped) == (5 if wide_gap else 3)
    resampled = source.resample(step, in_place=in_place)
    for actual_states in (stepped, list(resampled.states)):
        assert len(actual_states) == len(expected)
        for actual, reference in zip(actual_states, expected):
            np.testing.assert_allclose(
                _state_vector(actual), reference, rtol=2e-11, atol=1e-10
            )


@pytest.mark.parametrize("scale", (1e-100, 1, 1e100))
@pytest.mark.parametrize("vector", (False, True))
def test_lagrange_scaled_nodes(scale, vector):
    nodes = np.arange(-2.0, 3.0)
    values = nodes**4 - 2 * nodes + 3
    if vector:
        values = np.column_stack((values, -2 * values))
    polynomial = lagrange(nodes * scale, values)
    expected = 0.25**4 - 2 * 0.25 + 3
    if vector:
        expected = [expected, -2 * expected]
    np.testing.assert_allclose(polynomial(0.25 * scale), expected, rtol=1e-14)


@pytest.mark.parametrize("scale", (1e-100, 1, 1e100))
@pytest.mark.parametrize("vector", (False, True))
@pytest.mark.parametrize("reverse", (False, True))
def test_lagrange_preserves_constants_in_wide_gap(scale, vector, reverse):
    nodes = np.array([0, 3600, 3601, 3602, 3603, 3604], dtype=float)
    query = 900
    if reverse:
        nodes = 3604 - nodes[::-1]
        query = 3604 - query
    expected = np.array([7000, 7.5, 0]) if vector else 7000
    values = np.repeat(np.asarray(expected)[None], len(nodes), axis=0)
    polynomial = lagrange(nodes * scale, values)

    np.testing.assert_array_equal(polynomial(query * scale), expected)


def test_lagrange_single_node():
    polynomial = lagrange(np.array([12.0]), np.array([3.0]))
    assert polynomial(12) == 3
    assert polynomial(13) == 3
