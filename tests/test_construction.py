import datetime as dt
from xml.etree import ElementTree

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time

from oem import CURRENT_VERSION, OrbitEphemerisMessage
from oem.components import Covariance, EphemerisSegment, State


def _states(start="2026-01-01T00:00:00"):
    start = Time(start, scale="utc")
    epochs = (start, start + 60 * u.s)
    return [
        State(
            epochs[0],
            "EME2000",
            "Earth",
            [7000.0, 0.0, 0.0],
            [0.0, 7.5, 0.0],
        ),
        State(
            epochs[1],
            "EME2000",
            "Earth",
            [6985.0, 450.0, 0.0],
            [-0.48, 7.48, 0.0],
        ),
    ]


def _from_states(states, **fields):
    return OrbitEphemerisMessage.from_states(
        states,
        object_name="EXAMPLE SAT",
        object_id="2026-001A",
        originator="EXAMPLE",
        **fields,
    )


def test_from_states_infers_segment_fields():
    states = _states()

    oem = _from_states(
        iter(states),
        interpolation="LAGRANGE",
        interpolation_degree=1,
        useable_start_time=states[0].epoch,
        useable_stop_time=states[-1].epoch,
    )

    assert oem.version == CURRENT_VERSION
    assert oem.header["ORIGINATOR"] == "EXAMPLE"
    assert len(oem.segments) == 1
    assert oem.states == states
    metadata = oem.segments[0].metadata
    assert metadata["CENTER_NAME"] == "Earth"
    assert metadata["REF_FRAME"] == "EME2000"
    assert metadata["TIME_SYSTEM"] == "UTC"
    assert metadata["START_TIME"] == states[0].epoch
    assert metadata["STOP_TIME"] == states[-1].epoch
    assert metadata["USEABLE_START_TIME"] == states[0].epoch
    assert metadata["USEABLE_STOP_TIME"] == states[-1].epoch
    assert metadata["INTERPOLATION_DEGREE"] == 1


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_from_states_round_trip_with_covariance(tmp_path, file_format):
    states = _states()
    covariance = Covariance(states[0].epoch, "EME2000", np.eye(6))
    oem = _from_states(states, covariances=[covariance])
    output = tmp_path / "constructed.oem"

    oem.save_as(output, file_format=file_format)
    written = OrbitEphemerisMessage.open(output)

    assert written == oem
    assert written.covariances == [covariance]


@pytest.mark.parametrize("include_optional", [False, True])
def test_from_states_orders_xml_fields(tmp_path, include_optional):
    states = _states()
    fields = {}
    header_order = ["CREATION_DATE", "ORIGINATOR"]
    metadata_order = [
        "OBJECT_NAME",
        "OBJECT_ID",
        "CENTER_NAME",
        "REF_FRAME",
        "TIME_SYSTEM",
        "START_TIME",
        "STOP_TIME",
    ]
    if include_optional:
        fields = {
            "message_id": "OEM-TEST",
            "creation_date": states[0].epoch,
            "classification": "UNCLASSIFIED",
            "interpolation_degree": 1,
            "interpolation": "LAGRANGE",
            "useable_stop_time": states[-1].epoch,
            "useable_start_time": states[0].epoch,
            "stop_time": states[-1].epoch,
            "start_time": states[0].epoch,
            "time_system": "UTC",
            "ref_frame_epoch": states[0].epoch,
            "ref_frame": "EME2000",
            "center_name": "Earth",
        }
        header_order = ["CLASSIFICATION", *header_order, "MESSAGE_ID"]
        metadata_order.insert(4, "REF_FRAME_EPOCH")
        metadata_order[-1:-1] = ["USEABLE_START_TIME", "USEABLE_STOP_TIME"]
        metadata_order.extend(["INTERPOLATION", "INTERPOLATION_DEGREE"])
    oem = _from_states(states, **fields)
    output = tmp_path / "ordered.xml"

    oem.save_as(output, file_format="xml")
    tree = ElementTree.parse(output)

    assert [element.tag for element in tree.find("header")] == header_order
    assert [
        element.tag for element in tree.find("body/segment/metadata")
    ] == metadata_order
    assert OrbitEphemerisMessage.open(output) == oem


@pytest.mark.parametrize("include_optional", [False, True])
def test_from_segments_orders_xml_header(tmp_path, include_optional):
    segment = _from_states(_states()).segments[0]
    fields = {}
    header_order = ["CREATION_DATE", "ORIGINATOR"]
    if include_optional:
        fields = {
            "message_id": "OEM-TEST",
            "creation_date": Time("2026-01-01"),
            "classification": "UNCLASSIFIED",
        }
        header_order = ["CLASSIFICATION", *header_order, "MESSAGE_ID"]
    oem = OrbitEphemerisMessage.from_segments([segment], originator="EXAMPLE", **fields)
    output = tmp_path / "ordered.xml"

    oem.save_as(output, file_format="xml")
    tree = ElementTree.parse(output)

    assert [element.tag for element in tree.find("header")] == header_order
    assert OrbitEphemerisMessage.open(output) == oem


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("time_system,mixed_scales", [(None, True), ("TAI", False)])
def test_from_states_preserves_time_scales(
    tmp_path, file_format, time_system, mixed_scales
):
    states = _states()
    if mixed_scales:
        states[-1].epoch = states[-1].epoch.tai
    covariances = [
        Covariance((states[0].epoch - 60 * u.s).tai, "RTN", np.eye(6)),
        Covariance((states[-1].epoch + 60 * u.s).utc, "RTN", np.eye(6)),
    ]
    fields = {"time_system": time_system} if time_system else {}
    oem = _from_states(states, covariances=covariances, **fields)
    output = tmp_path / "time-scales.oem"
    oem.save_as(output, file_format=file_format)
    written = OrbitEphemerisMessage.open(output)

    scale = (time_system or "UTC").lower()
    for result in (oem, written):
        for actual, original in zip(
            result.states + result.covariances, states + covariances
        ):
            assert actual.epoch.scale == scale
            assert abs((actual.epoch - original.epoch).sec) < 1e-6
        metadata = result.segments[0].metadata
        for key, expected in (
            ("START_TIME", covariances[0].epoch),
            ("STOP_TIME", covariances[-1].epoch),
            ("USEABLE_START_TIME", states[0].epoch),
            ("USEABLE_STOP_TIME", states[-1].epoch),
        ):
            assert metadata[key].scale == scale
            assert abs((metadata[key] - expected).sec) < 1e-6
    assert states[0].epoch.scale == "utc"
    assert states[-1].epoch.scale == ("tai" if mixed_scales else "utc")
    assert covariances[0].epoch.scale == "tai"


def test_from_states_rejects_unsupported_time_system():
    with pytest.raises(ValueError, match="Unsupported TIME_SYSTEM"):
        _from_states(_states(), time_system="GPS")


@pytest.mark.parametrize("attribute,value", [("frame", "TEME"), ("center", "Mars")])
def test_from_states_rejects_mixed_coordinates(attribute, value):
    states = _states()
    setattr(states[-1], attribute, value)

    with pytest.raises(ValueError, match="must match"):
        _from_states(states)


@pytest.mark.parametrize("fields", [{"ref_frame": "TEME"}, {"center_name": "Mars"}])
def test_from_states_rejects_conflicting_coordinates(fields):
    with pytest.raises(ValueError, match="must match"):
        _from_states(_states(), **fields)


def test_from_states_accepts_matching_coordinates():
    states = _states()
    oem = _from_states(states, ref_frame="EME2000", center_name="Earth")

    assert oem.states == states


@pytest.mark.parametrize("offsets", [(0, 60, 60, 180), (0, 120, 60, 180)])
@pytest.mark.parametrize("constructor", ["from_states", "from_segments"])
def test_constructors_reject_nonincreasing_states(offsets, constructor):
    first = _states()[0]
    states = [first.copy() for _ in offsets]
    for state, offset in zip(states, offsets):
        state.epoch = first.epoch + offset * u.s

    if constructor == "from_segments":
        metadata = _from_states([states[0], states[-1]]).segments[0].metadata
        state_data = tuple(zip(*((state.epoch, *state.vector) for state in states)))
        segment = EphemerisSegment(metadata, state_data)
        with pytest.raises(ValueError, match="not ordered by epoch"):
            OrbitEphemerisMessage.from_segments([segment], originator="EXAMPLE")
    else:
        with pytest.raises(ValueError, match="not ordered by epoch"):
            _from_states(states)


def test_from_states_includes_covariances_in_data_bounds():
    states = _states()
    covariance = Covariance(states[-1].epoch + 60 * u.s, "EME2000", np.eye(6))

    oem = _from_states(states, covariances=[covariance])
    metadata = oem.segments[0].metadata

    assert metadata["START_TIME"] == states[0].epoch
    assert metadata["STOP_TIME"] == covariance.epoch
    assert metadata["USEABLE_START_TIME"] == states[0].epoch
    assert metadata["USEABLE_STOP_TIME"] == states[-1].epoch


@pytest.mark.parametrize(
    "bounds",
    [
        {"start_time": -60},
        {"stop_time": 120},
        {"start_time": -60, "useable_start_time": -30},
        {"stop_time": 120, "useable_stop_time": 90},
    ],
)
@pytest.mark.parametrize("with_covariance", (False, True))
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_from_states_limits_usable_bounds_to_state_data(
    tmp_path, bounds, with_covariance, file_format
):
    states = _states()
    fields = {key: states[0].epoch + offset * u.s for key, offset in bounds.items()}
    # Covariance inside the state span must not hide explicit missing coverage.
    covariances = (
        [Covariance(states[0].epoch, "EME2000", np.eye(6))] if with_covariance else None
    )

    oem = _from_states(states, covariances=covariances, **fields)
    path = tmp_path / "limited-coverage.oem"
    oem.save_as(path, file_format=file_format)

    for result in (oem, OrbitEphemerisMessage.open(path)):
        segment = result.segments[0]
        assert result.span == (states[0].epoch, states[-1].epoch)
        assert segment.span == result.span
        comparison = result - result
        assert comparison.segments[0].span == result.span
        for epoch in (states[0].epoch - 1 * u.s, states[-1].epoch + 1 * u.s):
            assert epoch not in result
            assert epoch not in segment
            assert epoch not in comparison
            for sample in (result, segment):
                with pytest.raises(ValueError, match="not contained"):
                    sample(epoch)
        for sample in result.steps(40):
            assert states[0].epoch <= sample.epoch <= states[-1].epoch
        for in_place in (False, True):
            resampled = result.resample(40, in_place=in_place)
            assert resampled.states[0].epoch == result.span[0]
            assert resampled.states[-1].epoch == result.span[-1]


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("bound", ("START_TIME", "STOP_TIME"))
@pytest.mark.parametrize("explicit_usable", (False, True))
def test_open_limits_usable_bounds_to_state_data(
    tmp_path, file_format, bound, explicit_usable
):
    states = _states()
    oem = _from_states(states)
    metadata = oem.segments[0].metadata
    index, offset = (0, -60) if bound == "START_TIME" else (-1, 60)
    outside = (states[index].epoch + offset * u.s).isot
    # Write an invalid supplier file without going through segment construction.
    metadata[bound] = outside
    if explicit_usable:
        metadata[f"USEABLE_{bound}"] = outside
    path = tmp_path / "missing-coverage.oem"
    oem.save_as(path, file_format=file_format)

    loaded = OrbitEphemerisMessage.open(path)
    assert loaded.span == (states[0].epoch, states[-1].epoch)
    assert loaded.segments[0].metadata[bound] == Time(outside, scale="utc")
    query = Time(outside, scale="utc")
    assert query not in loaded
    with pytest.raises(ValueError, match="not contained"):
        loaded(query)


@pytest.mark.parametrize("offsets", ((-120, -60), (120, 180)))
def test_from_states_rejects_usable_range_without_state_data(offsets):
    states = _states()
    start, stop = (states[0].epoch + offset * u.s for offset in offsets)

    with pytest.raises(
        ValueError, match="Usable time range does not overlap state data"
    ):
        _from_states(states, start_time=start, stop_time=stop)


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_open_rejects_usable_range_without_state_data(tmp_path, file_format):
    oem = _from_states(_states())
    metadata = oem.segments[0].metadata
    metadata["START_TIME"] = "2026-01-02T00:00:00"
    metadata["STOP_TIME"] = "2026-01-02T00:01:00"
    path = tmp_path / "no-coverage.oem"
    oem.save_as(path, file_format=file_format)

    with pytest.raises(
        ValueError, match="Usable time range does not overlap state data"
    ):
        OrbitEphemerisMessage.open(path)


def test_single_state_limits_usable_range_to_its_epoch():
    state = _states()[0]
    oem = _from_states(
        [state],
        start_time=state.epoch - 60 * u.s,
        stop_time=state.epoch + 60 * u.s,
    )

    assert oem.span == (state.epoch, state.epoch)
    assert oem(state.epoch) == state
    assert list(oem.steps(60)) == [state]


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("usable_bounds", ("start", "stop", "both"))
def test_state_coverage_preserves_valid_padding(tmp_path, file_format, usable_bounds):
    states = _states()
    fields = {}
    covariances = []
    if usable_bounds in ("start", "both"):
        covariances.append(Covariance(states[0].epoch - 60 * u.s, "EME2000", np.eye(6)))
        fields["useable_start_time"] = states[0].epoch + 10 * u.s
    if usable_bounds in ("stop", "both"):
        covariances.append(
            Covariance(states[-1].epoch + 60 * u.s, "EME2000", np.eye(6))
        )
        fields["useable_stop_time"] = states[-1].epoch - 10 * u.s
    oem = _from_states(states, covariances=covariances, **fields)
    path = tmp_path / "valid-coverage.oem"
    oem.save_as(path, file_format=file_format)

    for result in (oem, OrbitEphemerisMessage.open(path)):
        assert result.span[0] >= states[0].epoch
        assert result.span[1] <= states[-1].epoch
        for epoch in result.span:
            assert epoch in result
            assert result(epoch).epoch == epoch
        for epoch in (states[0].epoch - 1 * u.s, states[-1].epoch + 1 * u.s):
            assert epoch not in result
            with pytest.raises(ValueError, match="not contained"):
                result(epoch)


def test_from_segments_infers_version_and_creation_date():
    first = _from_states(_states()).segments[0]
    second = _from_states(_states("2026-01-02T00:00:00")).segments[0]

    oem = OrbitEphemerisMessage.from_segments(
        (segment for segment in (first, second)), originator="EXAMPLE"
    )

    assert oem.version == CURRENT_VERSION
    assert oem.header["ORIGINATOR"] == "EXAMPLE"
    assert isinstance(oem.header["CREATION_DATE"], Time)
    assert oem.segments == [first, second]


@pytest.mark.parametrize(
    "creation_date",
    [
        Time("2026-01-01T10:00:37", scale="tai"),
        dt.datetime(2026, 1, 1, 12, tzinfo=dt.timezone(dt.timedelta(hours=2))),
        dt.datetime(2026, 1, 1, 10),
        "2026-01-01T10:00:00",
    ],
)
def test_from_segments_converts_creation_date_to_utc(creation_date):
    segment = _from_states(_states()).segments[0]

    oem = OrbitEphemerisMessage.from_segments(
        [segment], originator="EXAMPLE", creation_date=creation_date
    )

    assert oem.header["CREATION_DATE"] == Time("2026-01-01T10:00:00", scale="utc")


@pytest.mark.parametrize(
    "fields",
    [
        {"unexpected": "value"},
        {"usable_stop_time": Time("2026-01-01")},
        {"version": "2.0"},
    ],
)
def test_from_states_rejects_invalid_fields(fields):
    with pytest.raises(TypeError, match="Unknown OEM field"):
        _from_states(_states(), **fields)


def test_from_states_requires_astropy_time_epochs():
    states = _states()
    for state in states:
        state.epoch = state.epoch.datetime

    with pytest.raises(TypeError, match="must be Astropy Time objects"):
        _from_states(states)


def test_from_states_rejects_mixed_state_vector_widths():
    states = _states()
    states[-1].acceleration = np.zeros(3)

    with pytest.raises(ValueError, match="mix acceleration"):
        _from_states(states)


def test_from_segments_rejects_segment_metadata():
    segment = _from_states(_states()).segments[0]

    with pytest.raises(TypeError, match="Segment metadata is not accepted"):
        OrbitEphemerisMessage.from_segments(
            [segment], originator="EXAMPLE", object_name="EXAMPLE SAT"
        )
