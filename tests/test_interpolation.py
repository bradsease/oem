import datetime as dt

import numpy as np
import pytest
from astropy import units
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import State
from oem.interp import (
    EphemerisInterpolator,
    HermitePolynomial,
    HermiteStateInterpolator,
    LagrangeStateInterpolator,
)

from .test_samples import SAMPLE_DIR


def _make_test_states(poly, t_step, count, accel=True):
    """Create state samples for testing.

    Args:
        poly (poly1d): Polynomial describing position history.
        t_step (float): State time step in seconds.
        count (int): Number of points to sample.
        accel (bool, optional): If True, output States will have accelerations.

    Returns:
        states (list): List of State with position, velocity, and acceleration
            following poly, poly.deriv, and poly.deriv.deriv, respectively.
            Epochs are DateTimes starting at the current time and stepping
            by t_step.
    """
    start_epoch = dt.datetime.now()
    epochs = [
        Time(start_epoch + dt.timedelta(seconds=t_step * idx)) for idx in range(count)
    ]
    positions = [poly([t_step * idx] * 3) for idx in range(count)]
    velocities = [poly.deriv()([t_step * idx] * 3) for idx in range(count)]
    if accel:
        accelerations = [
            poly.deriv().deriv()([t_step * idx] * 3) for idx in range(count)
        ]
        return (epochs, *zip(*positions), *zip(*velocities), *zip(*accelerations))
    else:
        return (epochs, *zip(*positions), *zip(*velocities))


def test_hermite_spice_reference():
    times = np.array([-1.0, 0.0, 3.0, 5.0])
    values = np.array([6.0, 5.0, 2210.0, 78180.0])
    derivatives = np.array([3.0, 0.0, 5115.0, 109395.0])

    value, derivative = HermitePolynomial(times, values, derivatives)(2.0)

    assert value == 141.0
    assert derivative == 456.0


def test_hermite_anise_regression():
    # Regression data from ANISE commit 47220637, validated against SPICE HRMINT.
    epoch = 773064069.1841084
    epochs = np.array(
        [
            773063753.0320327,
            773063842.6860328,
            773063932.1790327,
            773064021.5950327,
            773064111.0160326,
            773064200.4970326,
            773064290.0490326,
            773064379.5660326,
            773064467.8020325,
        ]
    )
    positions = np.array(
        [
            1264.0276092333008,
            1169.380111723055,
            1067.501355281949,
            958.9770086109238,
            844.4072328473662,
            724.4430188794065,
            599.8186349004518,
            471.46623936222625,
            342.04349989730264,
        ]
    )
    velocities = np.array(
        [
            -1.0119972729331588,
            -1.0982621220038147,
            -1.1773202325269372,
            -1.248793644639029,
            -1.3123304769876323,
            -1.3675873394086253,
            -1.414230273831576,
            -1.4519274117465721,
            -1.4801351852184736,
        ]
    )

    position, velocity = HermitePolynomial(epochs, positions, velocities)(epoch)

    assert position == pytest.approx(898.710335153595, abs=1e-8)
    assert velocity == pytest.approx(-1.2836208430532707, abs=1e-10)


def test_newton_hermite_spice_boundary_regression():
    samples = 12
    step = 900.0
    times = np.arange(samples) * step
    angular_rate = 2 * np.pi / 5400.0
    sample_indices = np.arange(samples)
    positions = 7000 * np.cos(angular_rate * times)
    positions += 1e-3 * np.sin(1.7 * sample_indices)
    velocities = -7000 * angular_rate * np.sin(angular_rate * times)
    velocities += 1e-6 * np.cos(2.3 * sample_indices)
    epoch = 256.5

    position, velocity = HermitePolynomial(times, positions, velocities)(epoch)

    assert position == pytest.approx(6690.275044353001, abs=1e-9)
    assert velocity == pytest.approx(-2.3948915947403475, abs=1e-11)


@pytest.mark.parametrize("has_accel", (True, False))
@pytest.mark.parametrize(
    "Interpolator, samples",
    ((LagrangeStateInterpolator, 8), (HermiteStateInterpolator, 4)),
)
def test_interpolators(Interpolator, samples, has_accel):
    position = np.poly1d([0.1, 0.1, 0.1])
    velocity = position.deriv()
    acceleration = velocity.deriv()
    time_step = 60

    states = _make_test_states(position, time_step, samples, accel=has_accel)
    interpolator = Interpolator(states)

    for elapsed in np.arange(0, (samples - 1) * time_step, 1):
        test_epoch = states[0][0] + TimeDelta(elapsed, format="sec")
        predict_pos, predict_vel, predict_accel = interpolator(test_epoch)
        np.testing.assert_almost_equal(predict_pos, position(elapsed))
        np.testing.assert_almost_equal(predict_vel, velocity(elapsed))
        if has_accel:
            np.testing.assert_almost_equal(predict_accel, acceleration(elapsed))


@pytest.mark.parametrize("has_accel", (True, False))
@pytest.mark.parametrize("method, order", (("LAGRANGE", 8), ("HERMITE", 9)))
def test_ephemeris_interpolator(method, order, has_accel):
    position = np.poly1d([0.1, 0.1, 0.1])
    velocity = position.deriv()
    acceleration = velocity.deriv()
    time_step = 30
    samples = 25

    states = _make_test_states(position, time_step, samples, accel=has_accel)
    interpolator = EphemerisInterpolator(states, method, order)

    for elapsed in np.arange(0, (samples - 1) * time_step, 5):
        test_epoch = states[0][0] + TimeDelta(elapsed, format="sec")
        predict_pos, predict_vel, predict_accel = interpolator(test_epoch)
        np.testing.assert_almost_equal(predict_pos, position(elapsed), 6)
        np.testing.assert_almost_equal(predict_vel, velocity(elapsed), 6)
        if has_accel:
            np.testing.assert_almost_equal(predict_accel, acceleration(elapsed), 6)


def test_linear_interpolation_sampling_interfaces():
    oem = OrbitEphemerisMessage.open(SAMPLE_DIR / "real" / "LEO_10s.oem")
    segment = oem.segments[0]
    segment.metadata["INTERPOLATION"] = "LINEAR"
    segment.metadata["INTERPOLATION_DEGREE"] = "1"

    epoch = segment.useable_start_time + TimeDelta(15, format="sec")
    states = list(segment.states)
    first, second = states[1:3]
    expected_position = (first.position + second.position) / 2
    expected_velocity = (first.velocity + second.velocity) / 2

    sampled = oem(epoch)
    np.testing.assert_allclose(sampled.position, expected_position)
    np.testing.assert_allclose(sampled.velocity, expected_velocity)

    stepped = next(state for state in oem.steps(15) if state.epoch == epoch)
    np.testing.assert_allclose(stepped.position, expected_position)
    np.testing.assert_allclose(stepped.velocity, expected_velocity)

    resampled = oem.resample(15)
    resampled_state = next(state for state in resampled.states if state.epoch == epoch)
    np.testing.assert_allclose(resampled_state.position, expected_position)
    np.testing.assert_allclose(resampled_state.velocity, expected_velocity)


@pytest.fixture
def mutable_interpolation_oem(request):
    has_accel = request.param
    states = []
    for seconds in range(0, 40, 10):
        epoch = Time(f"2025-01-01T00:00:{seconds:02d}", scale="utc", precision=6)
        states.append(
            State(
                epoch,
                "ICRF",
                "EARTH",
                [7000 + 0.001 * seconds**4, 0, 0],
                [0.004 * seconds**3, 0, 0],
                acceleration=[0.012 * seconds**2, 0, 0] if has_accel else None,
            )
        )
    return OrbitEphemerisMessage.from_states(
        states,
        object_name="TEST",
        object_id="2025-001A",
        originator="TEST",
        interpolation="LAGRANGE",
        interpolation_degree=3,
    )


@pytest.mark.parametrize("mutable_interpolation_oem", (True, False), indirect=True)
@pytest.mark.parametrize(
    "updates",
    (
        {"INTERPOLATION": "HERMITE"},
        {"INTERPOLATION_DEGREE": "1"},
        {"INTERPOLATION": "LINEAR", "INTERPOLATION_DEGREE": "1"},
    ),
)
def test_sampling_uses_updated_interpolation_metadata(
    mutable_interpolation_oem, updates, tmp_path
):
    oem = mutable_interpolation_oem
    segment = oem.segments[0]
    epoch = segment.useable_start_time + TimeDelta(5, format="sec")
    before = segment(epoch)
    for key, value in updates.items():
        segment.metadata[key] = value
    expected = segment.copy()(epoch)
    assert not np.allclose(before.position, expected.position, rtol=0, atol=1e-6)

    output = tmp_path / "updated.oem"
    oem.save_as(output)
    for actual in (
        segment(epoch),
        oem(epoch),
        list(segment.steps(5))[1],
        list(oem.steps(5))[1],
        OrbitEphemerisMessage.open(output)(epoch),
    ):
        np.testing.assert_allclose(actual.position, expected.position)
        np.testing.assert_allclose(actual.velocity, expected.velocity)
        if expected.acceleration is None:
            assert actual.acceleration is None
        else:
            np.testing.assert_allclose(actual.acceleration, expected.acceleration)


@pytest.mark.parametrize("mutable_interpolation_oem", (True, False), indirect=True)
@pytest.mark.parametrize("in_place", (True, False))
@pytest.mark.parametrize("use_segment", (True, False))
@pytest.mark.parametrize(
    "updates",
    (
        {"INTERPOLATION": "HERMITE"},
        {"INTERPOLATION_DEGREE": "1"},
        {"INTERPOLATION": "LINEAR", "INTERPOLATION_DEGREE": "1"},
    ),
)
def test_resampling_uses_updated_interpolation_metadata(
    mutable_interpolation_oem, updates, in_place, use_segment
):
    oem = mutable_interpolation_oem
    segment = oem.segments[0]
    epoch = segment.useable_start_time + TimeDelta(5, format="sec")
    segment(epoch)
    for key, value in updates.items():
        segment.metadata[key] = value
    expected = list(segment.copy().steps(5))

    source = segment if use_segment else oem
    resampled = source.resample(5, in_place=in_place)
    actual_states = list(resampled.states)
    assert len(actual_states) == len(expected)
    for actual, reference in zip(actual_states, expected):
        assert actual.epoch == reference.epoch
        np.testing.assert_allclose(actual.position, reference.position)
        np.testing.assert_allclose(actual.velocity, reference.velocity)
        if reference.acceleration is None:
            assert actual.acceleration is None
        else:
            np.testing.assert_allclose(actual.acceleration, reference.acceleration)


@pytest.mark.parametrize("mutable_interpolation_oem", (False,), indirect=True)
def test_interpolation_cache_reused_until_settings_change(mutable_interpolation_oem):
    segment = mutable_interpolation_oem.segments[0]
    epoch = segment.useable_start_time + TimeDelta(5, format="sec")
    segment(epoch)
    interpolator = segment._interpolator

    segment.metadata["OBJECT_NAME"] = "RENAMED"
    segment.metadata["INTERPOLATION"] = "lagrange"
    segment.metadata["INTERPOLATION_DEGREE"] = "03"
    segment(epoch)
    assert segment._interpolator is interpolator

    segment.metadata["INTERPOLATION_DEGREE"] = "1"
    segment(epoch)
    assert segment._interpolator is not interpolator
    updated = segment._interpolator
    segment(epoch)
    assert segment._interpolator is updated


@pytest.mark.parametrize("mutable_interpolation_oem", (False,), indirect=True)
def test_interpolation_cache_tracks_default_settings(mutable_interpolation_oem):
    segment = mutable_interpolation_oem.segments[0]
    epoch = segment.useable_start_time + TimeDelta(5, format="sec")
    segment(epoch)
    interpolator = segment._interpolator

    del segment.metadata._fields["INTERPOLATION"]
    del segment.metadata._fields["INTERPOLATION_DEGREE"]
    expected = segment.copy()(epoch)
    np.testing.assert_allclose(segment(epoch).position, expected.position)
    assert segment._interpolator is not interpolator
    default_interpolator = segment._interpolator

    segment.metadata["INTERPOLATION_DEGREE"] = "5"
    segment.metadata["INTERPOLATION"] = "LAGRANGE"
    segment(epoch)
    assert segment._interpolator is default_interpolator

    segment.metadata["INTERPOLATION_DEGREE"] = "1"
    expected = segment.copy()(epoch)
    np.testing.assert_allclose(segment(epoch).position, expected.position)
    assert segment._interpolator is not default_interpolator


@pytest.mark.parametrize("has_accel", (True, False))
@pytest.mark.parametrize(
    "method, order",
    (("LINEAR", 1), ("LAGRANGE", 3), ("HERMITE", 3), ("HERMITE", 7)),
)
@pytest.mark.parametrize(
    "seconds, elapsed, first_window",
    (
        ((0, 60, 61, 62, 63, 64), 59, True),
        ((0, 1, 2, 3, 4, 64), 5, False),
    ),
)
def test_irregular_interpolation_uses_bracketing_window(
    method, order, seconds, elapsed, first_window, has_accel
):
    start = Time("2025-01-01T00:00:00", scale="utc")
    epochs = tuple(start + TimeDelta(t, format="sec") for t in seconds)
    values = np.array(seconds, dtype=float)
    states = (
        epochs,
        *(tuple(values**power) for power in (2, 3, 4)),
        *(tuple(power * values ** (power - 1)) for power in (2, 3, 4)),
        *(tuple(power * (power - 1) * values ** (power - 2)) for power in (2, 3, 4)),
    )
    if not has_accel:
        states = states[:7]
    interpolator = EphemerisInterpolator(states, method, order)
    samples = interpolator._samples_required(order)
    window_start = 0 if first_window else len(seconds) - samples
    expected = interpolator.base_interpolator(
        tuple(column[window_start : window_start + samples] for column in states)
    )
    epoch = start + TimeDelta(elapsed, format="sec")

    for actual, reference in zip(interpolator(epoch), expected(epoch)):
        if reference is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-8)
    assert interpolator._cached_interpolator[0] == window_start

    for index, epoch in enumerate(epochs):
        position, velocity, acceleration = interpolator(epoch)
        np.testing.assert_allclose(position, [column[index] for column in states[1:4]])
        np.testing.assert_allclose(velocity, [column[index] for column in states[4:7]])
        if has_accel:
            np.testing.assert_allclose(
                acceleration, [column[index] for column in states[7:]]
            )
        else:
            assert acceleration is None

    for elapsed in np.linspace(seconds[0], seconds[-1], 33):
        epoch = start + TimeDelta(elapsed, format="sec")
        interpolator(epoch)
        index = interpolator._cached_interpolator[0]
        assert epochs[index] <= epoch <= epochs[index + samples - 1]


def _make_window_test_states(seconds, power):
    start = Time("2025-01-01T00:00:00", scale="utc")
    epochs = tuple(start + TimeDelta(t, format="sec") for t in seconds)
    values = np.array(seconds, dtype=float)
    zeros = np.zeros_like(values)
    return (
        epochs,
        values**power,
        zeros,
        zeros,
        power * values ** (power - 1),
        zeros,
        zeros,
    )


def test_lagrange_window_uses_nearest_mean():
    seconds = np.arange(9)
    states = _make_window_test_states(seconds, power=4)
    interpolator = EphemerisInterpolator(states, "LAGRANGE", 3)
    elapsed = 2.75
    epoch = states[0][0] + TimeDelta(elapsed, format="sec")

    # Select the required four-node window independently of the interpolator.
    means = [np.mean(seconds[index : index + 4]) for index in range(6)]
    window_start = min(range(len(means)), key=lambda i: abs(means[i] - elapsed))
    assert window_start == 1
    nodes = seconds[window_start : window_start + 4]
    basis = np.array(
        [
            np.prod((elapsed - np.delete(nodes, i)) / (node - np.delete(nodes, i)))
            for i, node in enumerate(nodes)
        ]
    )
    expected_position = np.dot(basis, nodes**4)
    expected_velocity = np.dot(basis, 4 * nodes**3)
    # Cubic interpolation need not reproduce a quartic between stored nodes.
    assert expected_position == pytest.approx(56.78125, rel=0, abs=1e-12)

    position, velocity, acceleration = interpolator(epoch)

    assert interpolator._cached_interpolator[0] == window_start
    np.testing.assert_allclose(position, [expected_position, 0, 0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(velocity, [expected_velocity, 0, 0], rtol=0, atol=1e-8)
    assert acceleration is None


def test_linear_window_brackets_epoch_in_interior_gap():
    seconds = (0, 1, 2, 100, 101, 102)
    states = _make_window_test_states(seconds, power=2)
    interpolator = EphemerisInterpolator(states, "LINEAR", 1)
    epoch = states[0][0] + TimeDelta(99, format="sec")

    position, velocity, acceleration = interpolator(epoch)

    selected = interpolator._cached_interpolator[0]
    assert states[0][selected] <= epoch <= states[0][selected + 1]
    assert selected == 2
    # Linear interpolation of t**2 between t=2 and t=100 at t=99.
    fraction = (99 - 2) / (100 - 2)
    expected_position = (1 - fraction) * 2**2 + fraction * 100**2
    expected_velocity = (1 - fraction) * (2 * 2) + fraction * (2 * 100)
    np.testing.assert_allclose(position, [expected_position, 0, 0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(velocity, [expected_velocity, 0, 0], rtol=0, atol=1e-8)
    assert acceleration is None


@pytest.mark.parametrize("in_place", (True, False))
def test_irregular_linear_interpolation_sampling_interfaces(in_place):
    start = Time("2025-01-01T00:00:00", scale="utc", precision=6)
    oem = OrbitEphemerisMessage.from_states(
        [
            State(
                start + TimeDelta(t, format="sec"),
                "ICRF",
                "EARTH",
                [7000 + 0.001 * t**2, 0, 0],
                [0.002 * t, 0, 0],
            )
            for t in (0, 60, 61)
        ],
        object_name="TEST",
        object_id="2025-001A",
        originator="TEST",
        interpolation="LINEAR",
        interpolation_degree=1,
    )
    epoch = start + TimeDelta(50, format="sec")
    expected_position = [7003, 0, 0]
    expected_velocity = [0.1, 0, 0]

    for sampled in (oem(epoch), oem.segments[0](epoch), list(oem.steps(50))[1]):
        np.testing.assert_allclose(sampled.position, expected_position)
        np.testing.assert_allclose(sampled.velocity, expected_velocity)

    resampled = oem.resample(50, in_place=in_place)
    np.testing.assert_allclose(resampled.states[1].position, expected_position)
    np.testing.assert_allclose(resampled.states[1].velocity, expected_velocity)


@pytest.mark.parametrize("method, order", (("HERMITE", 9), ("LAGRANGE", 5)))
def test_ephemeris_interpolator_caches_local_window(method, order):
    states = _make_test_states(np.poly1d([0.1, 0.1, 0.1]), 30, 10, accel=False)
    interpolator = EphemerisInterpolator(states, method, order)

    first = interpolator._get_best_interpolator(states[0][0])
    second = interpolator._get_best_interpolator(
        states[0][0] + TimeDelta(1, format="sec")
    )
    last = interpolator._get_best_interpolator(states[0][-1])
    first_again = interpolator._get_best_interpolator(states[0][0])

    assert second is first
    assert last is not first
    assert first_again is not last


@pytest.mark.parametrize("method, order", (("LAGRANGE", 7), ("HERMITE", 7)))
def test_ephemeris_interpolator_uses_available_short_segment_states(method, order):
    position = np.poly1d([0.1, 0.1, 0.1])
    velocity = position.deriv()
    states = _make_test_states(position, 60, 3, accel=False)
    interpolator = EphemerisInterpolator(states, method, order)

    for epoch, expected_position, expected_velocity in zip(
        states[0], zip(*states[1:4]), zip(*states[4:])
    ):
        predicted_position, predicted_velocity, _ = interpolator(epoch)
        np.testing.assert_allclose(predicted_position, expected_position)
        np.testing.assert_allclose(predicted_velocity, expected_velocity)

    epoch = states[0][0] + TimeDelta(30, format="sec")
    predicted_position, predicted_velocity, _ = interpolator(epoch)
    np.testing.assert_allclose(predicted_position, position(30))
    np.testing.assert_allclose(predicted_velocity, velocity(30))


def test_short_segment_uses_default_lagrange_interpolation():
    oem = OrbitEphemerisMessage.open(SAMPLE_DIR / "v2_0" / "valid" / "sample01.oem")
    segment = oem.segments[0]
    del segment.metadata._fields["INTERPOLATION"]
    del segment.metadata._fields["INTERPOLATION_DEGREE"]
    stored_state = next(segment.states)

    sampled_state = segment(stored_state.epoch)
    np.testing.assert_allclose(sampled_state.position, stored_state.position)
    np.testing.assert_allclose(sampled_state.velocity, stored_state.velocity)

    interior_epoch = stored_state.epoch + TimeDelta(30, format="sec")
    interior_state = segment(interior_epoch)
    assert np.all(np.isfinite(interior_state.position))
    assert np.all(np.isfinite(interior_state.velocity))


@pytest.mark.parametrize("method, order", (("LAGRANGE", 3), ("HERMITE", 3)))
def test_ephemeris_interpolator_retains_declared_degree_when_sufficient(method, order):
    position = np.poly1d([0.001, 0.1, 0.1, 0.1])
    velocity = position.deriv()
    states = _make_test_states(position, 60, 4, accel=False)
    interpolator = EphemerisInterpolator(states, method, order)

    epoch = states[0][0] + TimeDelta(30, format="sec")
    predicted_position, predicted_velocity, _ = interpolator(epoch)
    np.testing.assert_allclose(predicted_position, position(30))
    np.testing.assert_allclose(predicted_velocity, velocity(30))


@pytest.mark.parametrize(
    "coarse_file, fine_file",
    (
        ("GEO_60s.oem", "GEO_20s.oem"),
        ("MEO_60s.oem", "MEO_20s.oem"),
        ("LEO_60s.oem", "LEO_10s.oem"),
    ),
)
def test_ephemeris_accuracy(coarse_file, fine_file):
    fine_sample = SAMPLE_DIR / "real" / fine_file
    coarse_sample = SAMPLE_DIR / "real" / coarse_file
    fine_oem = OrbitEphemerisMessage.open(fine_sample)
    coarse_oem = OrbitEphemerisMessage.open(coarse_sample)

    for state in fine_oem.states:
        predict = coarse_oem(state.epoch)
        np.testing.assert_almost_equal(predict.position, state.position, 6)
        np.testing.assert_almost_equal(predict.velocity, state.velocity, 6)
        if state.has_accel:
            np.testing.assert_almost_equal(predict.acceleration, state.acceleration, 6)


@pytest.mark.parametrize("input_file", ("GEO_20s.oem", "MEO_20s.oem", "LEO_10s.oem"))
def test_ephemeris_stepping(input_file):
    sample_file = SAMPLE_DIR / "real" / input_file
    oem = OrbitEphemerisMessage.open(sample_file)

    for state in oem.steps(601):
        assert state.epoch in oem

    for segment in oem:
        for state in segment.steps(601):
            assert state.epoch in oem

    out_of_bounds_epoch = oem.span[0] - TimeDelta(1 * units.day)
    with pytest.raises(ValueError):
        oem(out_of_bounds_epoch)
    for segment in oem:
        with pytest.raises(ValueError):
            segment(out_of_bounds_epoch)


@pytest.mark.parametrize("input_file", ("GEO_20s.oem", "MEO_20s.oem", "LEO_10s.oem"))
def test_ephemeris_resample(input_file):
    sample_file = SAMPLE_DIR / "real" / input_file
    step_size = 600
    oem = OrbitEphemerisMessage.open(sample_file)
    new_oem = oem.resample(step_size)

    for idx in range(1, len(new_oem.states)):
        assert np.isclose(
            (new_oem.states[idx].epoch - new_oem.states[idx - 1].epoch).sec, step_size
        )


@pytest.mark.parametrize("target", ("message", "segment"))
def test_default_resample_returns_copy_and_preserves_input(target):
    message = OrbitEphemerisMessage.open(SAMPLE_DIR / "real" / "LEO_60s.oem")
    source = message if target == "message" else message.segments[0]
    original = source.copy()
    original_states = [state.copy() for state in source.states]
    assert len(original_states) == 61

    resampled = source.resample(600)

    assert resampled is not source
    assert source == original
    assert list(source.states) == original_states
    assert len(list(source.states)) == 61
    resampled_states = list(resampled.states)
    assert len(resampled_states) == 7
    for actual, expected in zip(resampled_states, original_states[::10]):
        assert actual.epoch.isclose(expected.epoch)
        np.testing.assert_allclose(
            actual.position, expected.position, rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            actual.velocity, expected.velocity, rtol=0, atol=1e-10
        )


@pytest.mark.parametrize("in_place", (True, False))
def test_segment_resample_sampling_uses_resampled_states(in_place, tmp_path):
    sample_file = SAMPLE_DIR / "real" / "LEO_10s.oem"
    oem = OrbitEphemerisMessage.open(sample_file)
    segment = oem.segments[0].resample(400, in_place=in_place)
    epoch = segment.useable_start_time + TimeDelta(1800, format="sec")

    sampled_state = segment(epoch)
    resampled_oem = OrbitEphemerisMessage(oem.header.copy(), [segment])
    output_file = tmp_path / "resampled.oem"
    resampled_oem.save_as(output_file)
    reconstructed_state = OrbitEphemerisMessage.open(output_file)(epoch)

    np.testing.assert_allclose(sampled_state.position, reconstructed_state.position)
    np.testing.assert_allclose(sampled_state.velocity, reconstructed_state.velocity)
