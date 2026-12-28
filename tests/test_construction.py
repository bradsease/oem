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


@pytest.mark.parametrize("with_covariance", [False, True])
def test_from_states_inferred_bounds_include_boundary_states(with_covariance):
    states = _states("2024-01-01T00:00:00.123789987")
    states[-1].epoch = Time("2024-01-01", scale="utc", precision=6) + 300 * u.s
    covariances = []
    if with_covariance:
        covariances.append(
            Covariance(Time("2024-01-01T00:06:00.000000123"), "RTN", np.eye(6))
        )

    message = _from_states(states, covariances=covariances)

    for state in states:
        assert state.epoch in message
        assert message(state.epoch).position == pytest.approx(state.position)
    if with_covariance:
        assert message.segments[0].metadata["STOP_TIME"] >= covariances[0].epoch
        assert covariances[0].epoch not in message


@pytest.mark.parametrize("known_index", [0, 1])
@pytest.mark.parametrize("explicit", [False, True])
def test_from_states_preserves_frame_epoch(known_index, explicit):
    states = _states()
    epoch = Time("2000-01-01T12:00:00", scale="tt")
    states[known_index].frame_epoch = epoch
    fields = {"ref_frame_epoch": epoch.tai} if explicit else {}

    message = _from_states(states, **fields)

    assert message.segments[0].metadata["REF_FRAME_EPOCH"].isclose(epoch)
    assert all(state.frame_epoch.isclose(epoch) for state in message.states)
    rebuilt = _from_states(message.states)
    assert rebuilt.segments[0].metadata["REF_FRAME_EPOCH"].isclose(epoch)


@pytest.mark.parametrize("explicit", [False, True])
def test_from_states_rejects_conflicting_frame_epochs(explicit):
    states = _states()
    states[0].frame_epoch = Time("2000-01-01T12:00:00", scale="tt")
    other_epoch = Time("2025-01-01T12:00:00", scale="tt")
    if explicit:
        fields = {"ref_frame_epoch": other_epoch}
    else:
        states[1].frame_epoch = other_epoch
        fields = {}

    with pytest.raises(ValueError, match="State frame epochs must match"):
        _from_states(states, **fields)


@pytest.mark.parametrize(
    ("frame_epoch", "time_system"),
    [
        (Time("2000-01-01T12:00:00", scale="tt"), "TDB"),
        (Time("2000-01-01T12:00:00.1234567", scale="tt"), "TT"),
        (Time("2000-01-01T12:00:00.1234567", scale="tt", precision=6), "TT"),
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_from_states_validates_unformatted_frame_epoch(
    frame_epoch, time_system, explicit
):
    states = _states()
    for state in states:
        state.frame_epoch = frame_epoch
    fields = {"time_system": time_system}
    if explicit:
        fields["ref_frame_epoch"] = getattr(frame_epoch, time_system.lower())

    message = _from_states(states, **fields)

    stored = message.segments[0].metadata["REF_FRAME_EPOCH"]
    assert stored.scale == time_system.lower()
    assert all(state.frame_epoch == stored for state in message.states)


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
def test_save_as_orders_fields_added_after_construction(tmp_path, file_format):
    oem = _from_states(_states())
    oem.header["CLASSIFICATION"] = "UNCLASSIFIED"
    metadata = oem.segments[0].metadata
    metadata["USEABLE_STOP_TIME"] = "2026-01-01T00:00:50"
    metadata["USEABLE_START_TIME"] = "2026-01-01T00:00:10"
    metadata["REF_FRAME_EPOCH"] = "2000-01-01T12:00:00"
    output = tmp_path / f"ordered.{file_format}"

    oem.save_as(output, file_format=file_format)

    header = ["CLASSIFICATION", "CREATION_DATE", "ORIGINATOR"]
    segment_metadata = [
        "OBJECT_NAME",
        "OBJECT_ID",
        "CENTER_NAME",
        "REF_FRAME",
        "REF_FRAME_EPOCH",
        "TIME_SYSTEM",
        "START_TIME",
        "USEABLE_START_TIME",
        "USEABLE_STOP_TIME",
        "STOP_TIME",
    ]
    if file_format == "xml":
        tree = ElementTree.parse(output)
        assert [e.tag for e in tree.find("header")] == header
        assert [e.tag for e in tree.find("body/segment/metadata")] == segment_metadata
    else:
        keys = [
            line.split(" = ")[0]
            for line in output.read_text().splitlines()
            if " = " in line
        ]
        assert keys == ["CCSDS_OEM_VERS", *header, *segment_metadata]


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


@pytest.mark.parametrize("representation", ("array", "tuple", "list"))
def test_from_segments_preserves_data_and_rechecks_mutated_epochs(representation):
    segment = _from_states(_states()).segments[0]
    epochs = Time(segment._state_data[0])
    if representation != "array":
        epochs = {"tuple": tuple, "list": list}[representation](epochs)
    state_data = (epochs, *segment._state_data[1:])
    segment._state_data = state_data

    message = OrbitEphemerisMessage.from_segments([segment], originator="EXAMPLE")

    assert message.segments[0] is segment
    assert segment._state_data is state_data
    assert segment._state_data[0] is epochs

    if representation == "array":
        epochs[1] = epochs[0]
    else:
        epochs[1][...] = epochs[0]
    with pytest.raises(ValueError, match="not ordered by epoch"):
        OrbitEphemerisMessage.from_segments([segment], originator="EXAMPLE")


def test_from_states_includes_covariances_in_data_bounds():
    states = _states()
    covariance = Covariance(states[-1].epoch + 60 * u.s, "EME2000", np.eye(6))

    oem = _from_states(states, covariances=[covariance])
    metadata = oem.segments[0].metadata

    assert metadata["START_TIME"] == states[0].epoch
    assert metadata["STOP_TIME"] == covariance.epoch
    assert metadata["USEABLE_START_TIME"] == states[0].epoch
    assert metadata["USEABLE_STOP_TIME"] == states[-1].epoch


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
