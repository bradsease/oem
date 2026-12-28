import numpy as np
import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.components import Covariance, State

from .test_samples import _get_test_files

pytestmark = pytest.mark.filterwarnings("ignore:Unsupported TIME_SYSTEM 'abcd'")


@pytest.mark.parametrize("filename", _get_test_files(version="v2_0", validity="valid"))
def test_state(filename):
    oem = OrbitEphemerisMessage.open(filename)
    state = oem.states[0]

    assert state == state.copy()
    if state.has_accel:
        assert len(state.vector) == 9
    else:
        assert len(state.vector) == 6

    str(state)


def test_state_equality_includes_frame_center_and_acceleration():
    state = State(
        Time("2020-01-01T00:00:00"),
        "ICRF",
        "EARTH",
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
    )

    assert state == state.copy()
    assert state != State(
        state.epoch,
        "GRC",
        state.center,
        state.position,
        state.velocity,
        state.acceleration,
    )
    assert state != State(
        state.epoch,
        state.frame,
        "MARS",
        state.position,
        state.velocity,
        state.acceleration,
    )
    assert state != State(
        state.epoch, state.frame, state.center, state.position, state.velocity
    )
    assert state != State(
        state.epoch,
        state.frame,
        state.center,
        state.position,
        state.velocity,
        [10, 8, 9],
    )


def test_state_frame_epoch_equality_and_copy():
    epoch = Time("2025-01-01", scale="utc")
    frame_epoch = Time("2000-01-01T12:00:00", scale="tt")
    state = State(
        epoch, "TOD", "EARTH", [7000, 0, 0], [0, 7.5, 0], frame_epoch=frame_epoch
    )
    copied = state.copy()
    assert copied == state
    assert copied.frame_epoch is not state.frame_epoch
    copied.frame_epoch = frame_epoch.utc
    assert copied == state
    copied.frame_epoch = epoch
    assert copied != state
    copied.frame_epoch = None
    assert copied != state
    assert state != copied


@pytest.mark.parametrize("filename", _get_test_files(version="v2_0", validity="valid"))
def test_covariance(filename):
    oem = OrbitEphemerisMessage.open(filename)
    if len(oem.covariances):
        covariance = oem.covariances[0]
        assert covariance == covariance.copy()
        str(covariance)


@pytest.mark.parametrize("changed", (None, "matrix", "epoch", "frame", "version"))
def test_covariance_equality_checks_each_field(changed):
    fields = {
        "epoch": Time("2026-01-01T00:00:00", scale="utc"),
        "frame": "EME2000",
        "matrix": np.eye(6),
        "version": "2.0",
    }
    covariance = Covariance(**fields)
    if changed is not None:
        fields[changed] = {
            "matrix": 2 * np.eye(6),
            "epoch": Time("2026-01-01T00:00:01", scale="utc"),
            "frame": "RTN",
            "version": "3.0",
        }[changed]
    other = Covariance(**fields)

    assert (covariance == other) == (changed is None)
    assert (other == covariance) == (changed is None)
    assert (covariance != other) == (changed is not None)
    assert (other != covariance) == (changed is not None)


@pytest.mark.parametrize("other", (None, object(), "covariance"))
def test_covariance_is_not_equal_to_unrelated_type(other):
    covariance = Covariance(Time("2026-01-01"), "EME2000", np.eye(6))

    assert covariance != other
    assert other != covariance


@pytest.mark.parametrize("version", ["1.0", "2.0", "3.0"])
@pytest.mark.parametrize("shape", [(5, 5), (7, 7), (6, 7), (36,), (6, 6, 1)])
def test_covariance_rejects_invalid_dimensions(version, shape):
    with pytest.raises(ValueError, match="6x6"):
        Covariance(Time("2026-01-01"), "EME2000", np.zeros(shape), version=version)


@pytest.mark.parametrize("version", ["1.0", "2.0", "3.0"])
def test_covariance_rejects_asymmetric_matrix(version):
    matrix = np.eye(6)
    matrix[0, 1] = 42

    with pytest.raises(ValueError, match="symmetric"):
        Covariance(Time("2026-01-01"), "EME2000", matrix, version=version)


def test_covariance_accepts_symmetric_matrix():
    values = np.arange(36).reshape(6, 6)
    matrix = values + values.T
    covariance = Covariance(Time("2026-01-01"), "RTN", matrix)

    np.testing.assert_array_equal(covariance.matrix, matrix)
