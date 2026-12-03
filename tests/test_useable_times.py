"""Regression coverage for independently optional usable-time bounds."""

from xml.etree import ElementTree

import numpy as np
import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.components import MetaDataSection


def _metadata(**bounds):
    return {
        "OBJECT_NAME": "TEST",
        "OBJECT_ID": "2025-001A",
        "CENTER_NAME": "EARTH",
        "REF_FRAME": "EME2000",
        "TIME_SYSTEM": "UTC",
        "START_TIME": "2025-01-01T00:00:00",
        **bounds,
        "STOP_TIME": "2025-01-01T00:03:00",
        "INTERPOLATION": "LINEAR",
        "INTERPOLATION_DEGREE": "1",
    }


def _write_message(path, version, file_format, metadata):
    header = {
        "CREATION_DATE": "2025-01-01T00:00:00",
        "ORIGINATOR": "TEST",
    }
    states = [
        {
            "EPOCH": f"2025-01-01T00:0{minute}:00",
            "X": "7000",
            "Y": str(450 * minute),
            "Z": "0",
            "X_DOT": "0",
            "Y_DOT": "7.5",
            "Z_DOT": "0",
        }
        for minute in range(4)
    ]
    if file_format == "kvn":
        lines = [f"CCSDS_OEM_VERS = {version}"]
        lines.extend(f"{key} = {value}" for key, value in header.items())
        lines.append("META_START")
        lines.extend(f"{key} = {value}" for key, value in metadata.items())
        lines.append("META_STOP")
        lines.extend(" ".join(state.values()) for state in states)
        path.write_text("\n".join(lines) + "\n")
    else:
        root = ElementTree.Element("oem", id="CCSDS_OEM_VERS", version=version)
        xml_header = ElementTree.SubElement(root, "header")
        for key, value in header.items():
            ElementTree.SubElement(xml_header, key).text = value
        segment = ElementTree.SubElement(
            ElementTree.SubElement(root, "body"), "segment"
        )
        xml_metadata = ElementTree.SubElement(segment, "metadata")
        for key, value in metadata.items():
            ElementTree.SubElement(xml_metadata, key).text = value
        data = ElementTree.SubElement(segment, "data")
        for state in states:
            entry = ElementTree.SubElement(data, "stateVector")
            for key, value in state.items():
                ElementTree.SubElement(entry, key).text = value
        ElementTree.ElementTree(root).write(
            path, encoding="UTF-8", xml_declaration=True
        )


@pytest.mark.parametrize("version", ("2.0", "3.0"))
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize(
    "include_start,include_stop",
    [(False, False), (True, True), (True, False), (False, True)],
)
def test_optional_useable_bounds(
    tmp_path, version, file_format, include_start, include_stop
):
    bounds = {}
    if include_start:
        bounds["USEABLE_START_TIME"] = "2025-01-01T00:01:00"
    if include_stop:
        bounds["USEABLE_STOP_TIME"] = "2025-01-01T00:02:00"
    metadata = _metadata(**bounds)
    source = tmp_path / f"input.{file_format}"
    _write_message(source, version, file_format, metadata)

    message = OrbitEphemerisMessage.open(source)
    start = Time(metadata.get("USEABLE_START_TIME", metadata["START_TIME"]))
    stop = Time(metadata.get("USEABLE_STOP_TIME", metadata["STOP_TIME"]))
    assert message.span == (start, stop)
    segment = message.segments[0]
    assert segment.span == (start, stop)
    assert ("USEABLE_START_TIME" in segment.metadata) is include_start
    assert ("USEABLE_STOP_TIME" in segment.metadata) is include_stop
    for epoch in (start, stop):
        assert epoch in message
        np.testing.assert_allclose(
            message(epoch).position,
            [7000, (epoch - Time(metadata["START_TIME"])).sec * 7.5, 0],
        )
    if include_start:
        assert Time(metadata["START_TIME"]) not in message
    if include_stop:
        assert Time(metadata["STOP_TIME"]) not in message
    assert message.copy() == message

    output = tmp_path / "converted.oem"
    OrbitEphemerisMessage.convert(
        source, output, "xml" if file_format == "kvn" else "kvn"
    )
    assert OrbitEphemerisMessage.open(output) == message


@pytest.mark.parametrize("version", ("2.0", "3.0"))
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize(
    "bounds,error",
    [
        (
            {"USEABLE_START_TIME": "2024-12-31T23:59:00"},
            "USEABLE_START_TIME before START_TIME",
        ),
        (
            {"USEABLE_START_TIME": "2025-01-01T00:04:00"},
            "USEABLE_START_TIME after USEABLE_STOP_TIME",
        ),
        (
            {"USEABLE_STOP_TIME": "2024-12-31T23:59:00"},
            "USEABLE_START_TIME after USEABLE_STOP_TIME",
        ),
        (
            {"USEABLE_STOP_TIME": "2025-01-01T00:04:00"},
            "USEABLE_STOP_TIME after STOP_TIME",
        ),
        (
            {
                "USEABLE_START_TIME": "2025-01-01T00:02:00",
                "USEABLE_STOP_TIME": "2025-01-01T00:01:00",
            },
            "USEABLE_START_TIME after USEABLE_STOP_TIME",
        ),
        ({"USEABLE_START_TIME": "not-a-time"}, None),
        ({"USEABLE_STOP_TIME": "not-a-time"}, None),
    ],
)
def test_open_rejects_invalid_useable_bounds(
    tmp_path, version, file_format, bounds, error
):
    source = tmp_path / f"invalid.{file_format}"
    _write_message(source, version, file_format, _metadata(**bounds))

    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.open(source)


@pytest.mark.parametrize(
    "bounds",
    [
        {"USEABLE_START_TIME": "2025-01-01T00:00:00"},
        {"USEABLE_START_TIME": "2025-01-01T00:03:00"},
        {"USEABLE_STOP_TIME": "2025-01-01T00:00:00"},
        {"USEABLE_STOP_TIME": "2025-01-01T00:03:00"},
    ],
)
def test_useable_bounds_allow_total_endpoints(bounds):
    metadata = MetaDataSection(_metadata(**bounds))
    assert metadata["START_TIME"] <= metadata.useable_start_time
    assert metadata.useable_start_time <= metadata.useable_stop_time
    assert metadata.useable_stop_time <= metadata["STOP_TIME"]
