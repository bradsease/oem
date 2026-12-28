import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.compare import StateCompare, _compatible_segment_frames
from oem.components import State

from .test_samples import SAMPLE_DIR


def test_state_self_difference():
    state = State(Time.now(), "ICRF", "EARTH", [1, 0, 0], [0, 1, 0], [0, 0, 1])
    compare = state - state
    assert compare.range == 0
    assert compare.range_rate == 0
    assert all(compare.position == 0)
    assert all(compare.velocity == 0)
    assert all(compare.position_ric == 0)
    assert all(compare.velocity_ric == 0)


@pytest.mark.parametrize("normal_acceleration", [None, 0.0, 1e-5, 1e-3, -1e-3])
@pytest.mark.parametrize("offset", np.eye(3))
def test_velocity_ric_fixed_offset(normal_acceleration, offset):
    epoch = Time("2025-01-01T00:00:00", scale="utc")
    acceleration = (
        None if normal_acceleration is None else [-0.008, 0, normal_acceleration]
    )
    origin = State(epoch, "EME2000", "EARTH", [7000, 0, 0], [0, 7.5, 0], acceleration)
    # At this epoch RIC axes coincide with the input axes. The target follows
    # a fixed RIC offset, including rotation about the radial axis.
    omega = np.array([(normal_acceleration or 0) / 7.5, 0, 7.5 / 7000])
    target = State(
        epoch,
        "EME2000",
        "EARTH",
        origin.position + offset,
        origin.velocity + np.cross(omega, offset),
    )
    comparison = target - origin

    np.testing.assert_allclose(comparison.position_ric, offset, atol=1e-12)
    np.testing.assert_allclose(comparison.velocity_ric, 0, atol=1e-12)


@pytest.mark.parametrize("normal_acceleration", [0.0, 1e-5, 1e-3, -1e-3])
def test_velocity_ric_matches_position_derivative(normal_acceleration):
    epoch = Time("2025-01-01T00:00:00", scale="utc")
    rotation = np.array([[0.36, -0.48, 0.8], [0.8, 0.6, 0], [-0.48, 0.64, 0.6]])
    position = rotation @ np.array([7000, 0, 0])
    velocity = rotation @ np.array([1, 7.5, 0])
    acceleration = rotation @ np.array([-0.008, 0.002, normal_acceleration])
    offset = np.array([1, 2, 3])
    relative_velocity = np.array([0.001, -0.002, 0.003])

    def comparison_at(seconds):
        time = epoch + TimeDelta(seconds, format="sec")
        origin = State(
            time,
            "EME2000",
            "EARTH",
            position + velocity * seconds + 0.5 * acceleration * seconds**2,
            velocity + acceleration * seconds,
            acceleration,
        )
        target = State(
            time,
            "EME2000",
            "EARTH",
            origin.position + offset + relative_velocity * seconds,
            origin.velocity + relative_velocity,
        )
        return target - origin

    dt = 0.01
    numerical_velocity = (
        comparison_at(dt).position_ric - comparison_at(-dt).position_ric
    ) / (2 * dt)
    np.testing.assert_allclose(
        comparison_at(0).velocity_ric, numerical_velocity, rtol=0, atol=1e-10
    )


def test_state_compare_transverse_range_rate():
    epoch = Time.now()
    origin = State(epoch, "ICRF", "EARTH", [0, 0, 0], [0, 0, 0])
    target = State(epoch, "ICRF", "EARTH", [1, 0, 0], [0, 2, 0])

    compare = StateCompare(origin, target)

    assert np.linalg.norm(compare.velocity) == 2
    assert compare.range_rate == 0


@pytest.mark.parametrize(
    ("target_position", "target_velocity", "expected"),
    [([2, 0, 0], [3, 0, 0], 3), ([2, 0, 0], [-3, 0, 0], -3)],
)
def test_state_compare_radial_range_rate(target_position, target_velocity, expected):
    epoch = Time.now()
    origin = State(epoch, "ICRF", "EARTH", [0, 0, 0], [0, 0, 0])
    target = State(epoch, "ICRF", "EARTH", target_position, target_velocity)

    assert StateCompare(origin, target).range_rate == expected


def test_state_compare_zero_range_rate():
    epoch = Time.now()
    origin = State(epoch, "ICRF", "EARTH", [1, 2, 3], [0, 0, 0])
    target = State(epoch, "ICRF", "EARTH", [1, 2, 3], [1, 2, 3])

    assert StateCompare(origin, target).range_rate == 0


def test_state_compare_frame_mismatch():
    epoch = Time.now()
    origin = State(epoch, "ICRF", "EARTH", [1, 0, 0], [0, 1, 0])
    target1 = State(epoch, "GRC", "EARTH", [1, 0, 0], [0, 1, 0])
    target2 = State(epoch, "ICRF", "MARS", [1, 0, 0], [0, 1, 0])
    with pytest.raises(ValueError):
        StateCompare(origin, target1)
    with pytest.raises(ValueError):
        StateCompare(origin, target2)


def test_state_compare_noninertial():
    state = State(Time.now(), "GRC", "EARTH", [1, 0, 0], [0, 1, 0])
    with pytest.raises(NotImplementedError):
        StateCompare(state, state).velocity


@pytest.mark.parametrize("frame", ["ITRF1997", "ITRF2014", "ITRF2020"])
def test_state_compare_noninertial_itrf_aliases(frame):
    state = State(Time.now(), frame, "EARTH", [1, 0, 0], [0, 1, 0])
    with pytest.raises(NotImplementedError):
        StateCompare(state, state).velocity


def test_state_compare_nonstandard():
    state = State(Time.now(), "ABCD", "EARTH", [1, 0, 0], [0, 1, 0])
    with pytest.warns(UserWarning):
        StateCompare(state, state)


def test_state_compare_epoch_mismatch():
    origin = State(Time.now(), "ICRF", "EARTH", [1, 0, 0], [0, 1, 0])
    target = State(Time.now(), "ICRF", "EARTH", [1, 0, 0], [0, 1, 0])
    with pytest.raises(ValueError):
        StateCompare(origin, target)


def test_segment_self_compare():
    test_file_path = SAMPLE_DIR / "real" / "GEO_20s.oem"
    segment = OrbitEphemerisMessage.open(test_file_path).segments[0]
    compare = segment - segment
    assert not compare.is_empty
    for state_compare in compare.steps(600):
        assert state_compare.range == 0 and state_compare.range_rate == 0


def test_segment_compare_mismatch():
    test_file_path = SAMPLE_DIR / "real" / "GEO_20s.oem"
    segment1 = OrbitEphemerisMessage.open(test_file_path).segments[0]
    segment2 = segment1.copy()
    _ = segment1 - segment2
    segment2.metadata["CENTER_NAME"] = "MARS"
    with pytest.raises(ValueError):
        _ = segment1 - segment2


def test_ephemeris_self_compare():
    test_file_path = SAMPLE_DIR / "real" / "GEO_20s.oem"
    oem = OrbitEphemerisMessage.open(test_file_path)
    compare = oem - oem

    assert not compare.is_empty
    segment = compare.segments[0]
    assert segment.start_time < segment.stop_time
    np.testing.assert_almost_equal(compare(segment.start_time).position_ric, 0)

    for state_compare in compare.steps(600):
        assert state_compare.range == 0 and state_compare.range_rate == 0
        assert state_compare.epoch in compare
        np.testing.assert_almost_equal(state_compare.position_ric, 0)
        np.testing.assert_almost_equal(state_compare.velocity_ric, 0)


def test_real_reference_ric():
    test_origin_path = SAMPLE_DIR / "real" / "CompareExample1.oem"
    test_target_path = SAMPLE_DIR / "real" / "CompareExample2.oem"
    origin = OrbitEphemerisMessage.open(test_origin_path)
    target = OrbitEphemerisMessage.open(test_target_path)
    compare = target - origin
    assert not compare.is_empty
    for state_compare in compare.steps(600):
        np.testing.assert_almost_equal(state_compare.range, 1.165554784013)
        np.testing.assert_almost_equal(
            state_compare.position_ric,
            np.array([-0.000101713843, -1.165554779575, 0.0]),
            decimal=6,
        )
        np.testing.assert_almost_equal(state_compare.velocity_ric, 0)


def _linear_ephemeris(
    start, spans, position_offset=(0, 0, 0), velocity_offset=(0, 0, 0)
):
    segments = []
    for bounds in spans:
        states = [
            State(
                start + TimeDelta(seconds, format="sec"),
                "ICRF",
                "EARTH",
                np.array([7000, 7.5 * seconds, 0])
                + position_offset
                + np.asarray(velocity_offset) * seconds,
                np.array([0, 7.5, 0]) + velocity_offset,
            )
            for seconds in bounds
        ]
        segment = OrbitEphemerisMessage.from_states(
            states,
            object_name="TEST",
            object_id="2025-001A",
            originator="TEST",
            interpolation="LINEAR",
            interpolation_degree=1,
        ).segments[0]
        segments.append(segment)
    return OrbitEphemerisMessage.from_segments(segments, originator="TEST")


@pytest.mark.parametrize("file_format", [None, "kvn", "xml"])
@pytest.mark.parametrize(
    "origin_scale,target_scale,compatible",
    [
        (None, None, True),
        ("tt", "tt", True),
        ("tt", "utc", True),
        ("tt", "tai", True),
        ("tt", "different", False),
        ("tt", "nearby", False),
        ("tt", None, False),
        (None, "tt", False),
    ],
)
def test_compare_reference_frame_epochs(
    tmp_path, file_format, origin_scale, target_scale, compatible
):
    start = Time("2025-01-01T00:00:00", scale="utc")
    frame_epoch = Time("2000-01-01T12:00:00", scale="tt", precision=6)
    messages = []
    for index, scale in enumerate((origin_scale, target_scale)):
        fields = {}
        if scale is not None:
            if scale == "different":
                epoch = Time("2025-01-01T12:00:00", scale="tt", precision=6)
            elif scale == "nearby":
                epoch = frame_epoch + TimeDelta(1e-6, format="sec")
            else:
                epoch = getattr(frame_epoch, scale)
            fields = {"time_system": epoch.scale.upper(), "ref_frame_epoch": epoch}
        message = OrbitEphemerisMessage.from_states(
            [
                State(
                    start + TimeDelta(seconds, format="sec"),
                    "TOD",
                    "EARTH",
                    [7000, 7.5 * seconds, 0],
                    [0, 7.5, 0],
                )
                for seconds in (0, 100)
            ],
            object_name="TEST",
            object_id="2025-001A",
            originator="TEST",
            **fields,
        )
        if file_format:
            path = tmp_path / f"{index}.{file_format}"
            message.save_as(path, file_format=file_format)
            message = OrbitEphemerisMessage.open(path)
        messages.append(message)
        expected_epoch = message.segments[0].metadata
        for state in (
            message(start),
            message.states[0],
            next(message.steps(50)),
            next(message.segments[0].states),
        ):
            if scale is None:
                assert state.frame_epoch is None
            else:
                assert state.frame_epoch.isclose(expected_epoch["REF_FRAME_EPOCH"])
            assert state == state.copy()

    for origin, target in (messages, messages[::-1]):
        comparison = target - origin
        if compatible:
            assert (target(start) - origin(start)).range == pytest.approx(0, abs=1e-8)
            assert not comparison.is_empty
            segment_comparison = target.segments[0] - origin.segments[0]
            assert not segment_comparison.is_empty
            for sampled in (comparison, segment_comparison):
                assert sampled(start).range == pytest.approx(0, abs=1e-8)
                for state in sampled.steps(50):
                    assert state.range == pytest.approx(0, abs=1e-8)
        else:
            assert comparison.is_empty
            assert list(comparison.steps(50)) == []
            with pytest.raises(ValueError, match="frame epoch mismatch"):
                target.segments[0] - origin.segments[0]
            with pytest.raises(ValueError, match="frame epoch mismatch"):
                target(start) - origin(start)


@pytest.mark.parametrize("reverse", [False, True])
def test_multisegment_compare_skips_incompatible_frame_epochs(reverse):
    start = Time("2025-01-01T00:00:00", scale="utc")
    spans = ((0, 100), (200, 300), (400, 500))
    origin = _linear_ephemeris(start, spans)
    target = _linear_ephemeris(start, spans, position_offset=(1, 0, 0))
    origin.segments[1].metadata["REF_FRAME_EPOCH"] = "2000-01-01T12:00:00"
    target.segments[1].metadata["REF_FRAME_EPOCH"] = "2025-01-01T12:00:00"

    comparison = origin - target if reverse else target - origin

    assert [segment.span for segment in comparison] == [
        origin.segments[index].span for index in (0, 2)
    ]
    assert start + TimeDelta(250, format="sec") not in comparison
    for state in comparison.steps(50):
        np.testing.assert_allclose(state.position, [-1 if reverse else 1, 0, 0])


def test_ephemeris_compare_checks_segment_compatibility_once(monkeypatch):
    start = Time("2025-01-01T00:00:00", scale="utc")
    origin = _linear_ephemeris(start, ((0, 100), (200, 300)))
    target = _linear_ephemeris(start, ((0, 100), (200, 300)), position_offset=(1, 0, 0))
    calls = 0

    def track_check(origin_metadata, target_metadata):
        nonlocal calls
        calls += 1
        return _compatible_segment_frames(origin_metadata, target_metadata)

    monkeypatch.setattr("oem.compare._compatible_segment_frames", track_check)

    comparison = target - origin

    assert len(comparison.segments) == 2
    assert calls == len(origin.segments) * len(target.segments)


@pytest.mark.parametrize(
    ("frame", "center"),
    (("GCRF", "EARTH"), ("ICRF", "MARS"), ("GCRF", "MARS")),
)
def test_multisegment_self_compare_mixed_frames_and_centers(frame, center):
    start = Time("2025-01-01T00:00:00", scale="utc")
    ephemeris = _linear_ephemeris(start, ((0, 100), (200, 300)))
    ephemeris.segments[1].metadata["REF_FRAME"] = frame
    ephemeris.segments[1].metadata["CENTER_NAME"] = center

    compare = ephemeris - ephemeris

    assert not compare.is_empty
    assert len(compare.segments) == 2
    samples = list(compare.steps(50))
    np.testing.assert_allclose(
        [(state.epoch - start).sec for state in samples],
        (0, 50, 100, 200, 250, 300),
        rtol=0,
        atol=1e-8,
    )
    for state in samples:
        assert state.epoch in compare
        np.testing.assert_array_equal(compare(state.epoch).position, 0)
        assert state.range == 0
        assert state.range_rate == 0
    assert start + TimeDelta(150, format="sec") not in compare


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize(
    ("frame", "center"),
    (("GCRF", "EARTH"), ("ICRF", "MARS"), ("GCRF", "MARS")),
)
def test_ephemeris_compare_keeps_only_compatible_overlaps(frame, center, reverse):
    start = Time("2025-01-01T00:00:00", scale="utc")
    offset = np.array([1, -2, 3])
    origin = _linear_ephemeris(start, ((0, 100), (200, 300)))
    target = _linear_ephemeris(start, ((20, 80), (220, 280)), offset)
    target.segments[1].metadata["REF_FRAME"] = frame
    target.segments[1].metadata["CENTER_NAME"] = center

    compare = origin - target if reverse else target - origin

    assert not compare.is_empty
    assert len(compare.segments) == 1
    samples = list(compare.steps(30))
    assert len(samples) == 3
    sign = -1 if reverse else 1
    for state, seconds in zip(samples, (20, 50, 80)):
        epoch = state.epoch
        assert (epoch - start).sec == pytest.approx(seconds, abs=1e-8)
        assert epoch in compare
        np.testing.assert_allclose(state.position, sign * offset, atol=1e-10)
        np.testing.assert_allclose(compare(epoch).position, sign * offset, atol=1e-10)
    epoch = start + TimeDelta(250, format="sec")
    assert epoch not in compare
    with pytest.raises(ValueError, match="not contained in EphemerisCompare"):
        compare(epoch)


@pytest.mark.parametrize("target_span", ((20, 80), (200, 300)))
@pytest.mark.parametrize(
    ("frame", "center"),
    (("GCRF", "EARTH"), ("ICRF", "MARS"), ("GCRF", "MARS")),
)
def test_incompatible_ephemerides_compare_empty_but_segments_raise(
    frame, center, target_span
):
    start = Time("2025-01-01T00:00:00", scale="utc")
    origin = _linear_ephemeris(start, ((0, 100),))
    target = _linear_ephemeris(start, (target_span,))
    target.segments[0].metadata["REF_FRAME"] = frame
    target.segments[0].metadata["CENTER_NAME"] = center

    for compare in (target - origin, origin - target):
        assert compare.is_empty
        assert compare.segments == []
        assert list(compare.steps(30)) == []
        assert start not in compare
        with pytest.raises(ValueError, match="not contained in EphemerisCompare"):
            compare(start)
    for first, second in ((origin, target), (target, origin)):
        with pytest.raises(ValueError, match="frame or central body mismatch"):
            first.segments[0] - second.segments[0]


@pytest.mark.parametrize("reverse", (False, True))
def test_multisegment_compare_overlap_sampling_and_gaps(reverse):
    start = Time("2025-01-01T00:00:00", scale="utc")
    offset = np.array([1, -2, 3])
    relative_velocity = np.array([0.01, 0.02, -0.01])
    origin = _linear_ephemeris(start, ((0, 100), (200, 300)))
    target = _linear_ephemeris(
        start, ((20, 80), (90, 230), (250, 350)), offset, relative_velocity
    )
    compare = origin - target if reverse else target - origin
    sign = -1 if reverse else 1

    # One target segment overlaps two origin segments; gaps must remain gaps.
    expected_spans = ((20, 80), (90, 100), (200, 230), (250, 300))
    assert not compare.is_empty
    assert len(compare.segments) == len(expected_spans)
    for segment, bounds in zip(compare, expected_spans):
        assert not segment.is_empty
        assert segment.span == (segment.start_time, segment.stop_time)
        np.testing.assert_allclose(
            [(epoch - start).sec for epoch in segment.span],
            bounds,
            rtol=0,
            atol=1e-8,
        )
        for epoch in (
            segment.start_time,
            segment.start_time + (segment.stop_time - segment.start_time) / 2,
            segment.stop_time,
        ):
            assert epoch in segment and epoch in compare
            seconds = (epoch - start).sec
            expected_position = sign * (offset + relative_velocity * seconds)
            for actual in (segment(epoch), compare(epoch)):
                assert actual.epoch == epoch
                np.testing.assert_allclose(
                    actual.position, expected_position, atol=1e-10
                )
                np.testing.assert_allclose(actual.velocity, sign * relative_velocity)
                assert actual.range == pytest.approx(np.linalg.norm(expected_position))
                assert actual.range_rate == pytest.approx(
                    np.dot(expected_position, sign * relative_velocity)
                    / np.linalg.norm(expected_position)
                )

    samples = list(compare.steps(40))
    np.testing.assert_allclose(
        [(state.epoch - start).sec for state in samples],
        (20, 60, 80, 90, 100, 200, 230, 250, 290, 300),
        rtol=0,
        atol=1e-8,
    )
    for state in samples:
        np.testing.assert_allclose(
            state.position,
            sign * (offset + relative_velocity * (state.epoch - start).sec),
            atol=1e-10,
        )

    for seconds in (-1, 10, 85, 150, 240, 325, 351):
        epoch = start + TimeDelta(seconds, format="sec")
        assert epoch not in compare
        with pytest.raises(ValueError, match="not contained in EphemerisCompare"):
            compare(epoch)
        for segment in compare:
            assert epoch not in segment
            with pytest.raises(ValueError, match="not contained in SegmentCompare"):
                segment(epoch)


@pytest.mark.parametrize("level", ("ephemeris", "segment"))
@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize(
    "origin_bounds, target_bounds",
    (
        ((0, 60), (60, 120)),
        ((60,), (60,)),
        ((0, 120), (60,)),
        ((0, 60), (60,)),
        ((60, 120), (60,)),
    ),
    ids=(
        "touching",
        "singleton-self",
        "singleton-interior",
        "singleton-stop",
        "singleton-start",
    ),
)
def test_compare_keeps_single_epoch_overlap(
    origin_bounds, target_bounds, reverse, level
):
    start = Time("2025-01-01T00:00:00", scale="utc")
    boundary = Time("2025-01-01T00:01:00", scale="utc")
    origin = _linear_ephemeris(start, (origin_bounds,))
    target = (
        origin
        if origin_bounds == target_bounds
        else _linear_ephemeris(start, (target_bounds,), (1, -2, 3))
    )
    if level == "segment":
        origin, target = origin.segments[0], target.segments[0]
    if reverse:
        origin, target = target, origin

    assert boundary in origin and boundary in target
    expected = target(boundary) - origin(boundary)
    comparison = target - origin

    assert not comparison.is_empty
    assert boundary in comparison
    segment = comparison.segments[0] if level == "ephemeris" else comparison
    if level == "ephemeris":
        assert len(comparison.segments) == 1
    assert segment.start_time == boundary
    assert segment.stop_time == boundary
    assert segment.span == (boundary, boundary)
    np.testing.assert_array_equal(comparison(boundary).position, expected.position)
    np.testing.assert_array_equal(comparison(boundary).velocity, expected.velocity)
    assert comparison(boundary).range == expected.range

    samples = list(comparison.steps(30))
    assert len(samples) == 1
    assert samples[0].epoch == boundary
    np.testing.assert_array_equal(samples[0].position, expected.position)
    np.testing.assert_array_equal(samples[0].velocity, expected.velocity)
    for seconds in (-1, 1):
        epoch = boundary + TimeDelta(seconds, format="sec")
        assert epoch not in comparison
        with pytest.raises(ValueError, match="not contained in"):
            comparison(epoch)


@pytest.mark.parametrize("target_span", ((101, 200), (200, 300)))
def test_disjoint_compare_has_no_overlap(target_span):
    start = Time("2025-01-01T00:00:00", scale="utc")
    origin = _linear_ephemeris(start, ((0, 100),))
    target = _linear_ephemeris(start, (target_span,))
    compare = target - origin
    segment = target.segments[0] - origin.segments[0]

    assert compare.is_empty
    assert compare.segments == []
    assert list(compare) == []
    assert list(compare.steps(40)) == []
    assert segment.is_empty
    assert segment.span is None
    for attribute in ("start_time", "stop_time"):
        with pytest.raises(ValueError, match="contains no overlapping state"):
            getattr(segment, attribute)
    for seconds in (0, 100, 150, 200, 300):
        epoch = start + TimeDelta(seconds, format="sec")
        assert epoch not in compare and epoch not in segment
        with pytest.raises(ValueError, match="not contained in EphemerisCompare"):
            compare(epoch)
        with pytest.raises(ValueError, match="not contained in SegmentCompare"):
            segment(epoch)


@pytest.mark.parametrize(
    "changes",
    [
        {"REF_FRAME": "GCRF"},
        {"CENTER_NAME": "MARS"},
        {"REF_FRAME": "GCRF", "CENTER_NAME": "MARS"},
    ],
)
def test_mixed_metadata_ephemeris_self_compare(changes):
    start = Time("2025-01-01T00:00:00", scale="utc")
    ephemeris = _linear_ephemeris(start, ((0, 100), (200, 300)))
    for key, value in changes.items():
        ephemeris.segments[1].metadata[key] = value

    comparison = ephemeris - ephemeris

    assert not comparison.is_empty
    assert [segment.span for segment in comparison] == [
        segment.span for segment in ephemeris
    ]
    for state in comparison.steps(40):
        assert state.epoch in comparison
        np.testing.assert_array_equal(state.position, 0)
        np.testing.assert_array_equal(state.velocity, 0)


@pytest.mark.parametrize(
    "field,value", [("REF_FRAME", "GCRF"), ("CENTER_NAME", "MARS")]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_ephemeris_compare_skips_incompatible_overlap(field, value, reverse):
    start = Time("2025-01-01T00:00:00", scale="utc")
    spans = ((0, 100), (200, 300), (400, 500))
    offset = np.array([1, -2, 3])
    origin = _linear_ephemeris(start, spans)
    target = _linear_ephemeris(start, spans, offset)
    target.segments[1].metadata[field] = value

    comparison = origin - target if reverse else target - origin

    assert not comparison.is_empty
    assert [segment.span for segment in comparison] == [
        origin.segments[index].span for index in (0, 2)
    ]
    skipped_epoch = Time("2025-01-01T00:04:00", scale="utc")
    assert skipped_epoch in origin and skipped_epoch in target
    assert skipped_epoch not in comparison
    with pytest.raises(ValueError, match="not contained in EphemerisCompare"):
        comparison(skipped_epoch)
    samples = list(comparison.steps(60))
    assert len(samples) == 6
    for state in samples:
        np.testing.assert_allclose(state.position, -offset if reverse else offset)
        np.testing.assert_array_equal(state.velocity, 0)


@pytest.mark.parametrize(
    "field,value", [("REF_FRAME", "GCRF"), ("CENTER_NAME", "MARS")]
)
@pytest.mark.parametrize("target_span", [(0, 100), (200, 300)])
@pytest.mark.parametrize("reverse", [False, True])
def test_ephemeris_compare_all_incompatible(field, value, target_span, reverse):
    start = Time("2025-01-01T00:00:00", scale="utc")
    origin = _linear_ephemeris(start, ((0, 100),))
    target = _linear_ephemeris(start, (target_span,))
    target.segments[0].metadata[field] = value

    # Direct segment comparisons must still reject incompatible metadata.
    with pytest.raises(ValueError, match="frame or central body mismatch"):
        if reverse:
            origin.segments[0] - target.segments[0]
        else:
            target.segments[0] - origin.segments[0]

    comparison = origin - target if reverse else target - origin

    assert comparison.is_empty
    assert comparison.segments == []
    assert list(comparison) == []
    assert list(comparison.steps(60)) == []
    assert start not in comparison
    with pytest.raises(ValueError, match="not contained in EphemerisCompare"):
        comparison(start)

def test_iterate_comparison_samples_by_segment():
    start = Time("2025-01-01T00:00:00", scale="utc")
    ephemeris = _linear_ephemeris(start, ((0, 120), (180, 300)))
    compare = ephemeris - ephemeris

    samples = []
    for segment_compare in compare:
        segment_samples = []
        for state_compare in segment_compare.steps(60):
            assert state_compare.range == 0
            segment_samples.append((state_compare.epoch - start).sec)
        samples.append(segment_samples)

    np.testing.assert_allclose(
        samples, ((0, 60, 120), (180, 240, 300)), rtol=0, atol=1e-8
    )

