"""Reject ambiguous singleton fields without rejecting repeatable XML elements."""

from copy import deepcopy
from xml.etree import ElementTree

import numpy as np
import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.components import Covariance, State


@pytest.fixture(scope="module", params=("2.0", "3.0"))
def xml_message(request, tmp_path_factory):
    segments = []
    for minute in (0, 1):
        epochs = [
            Time(f"2024-01-01T00:{minute:02d}:{second:02d}", scale="utc")
            for second in (0, 10, 20)
        ]
        message = OrbitEphemerisMessage.from_states(
            [
                State(epoch, "EME2000", "EARTH", [7000, 0, 0], [0, 7.5, 0], [0, 0, 0])
                for epoch in epochs
            ],
            covariances=[Covariance(epoch, "RTN", np.eye(6)) for epoch in epochs],
            object_name="TEST",
            object_id="2024-001A",
            originator="TEST",
            ccsds_oem_vers=request.param,
        )
        segments.extend(message.segments)
    message = OrbitEphemerisMessage.from_segments(segments, originator="TEST")
    source = tmp_path_factory.mktemp(f"xml-{request.param}") / "source.xml"
    message.save_as(source, file_format="xml")
    return source, message


@pytest.mark.parametrize("qualified", (False, True))
@pytest.mark.parametrize("conflicting", (False, True))
@pytest.mark.parametrize(
    ("path", "field", "value"),
    (
        ("header", "ORIGINATOR", "OTHER"),
        ("header", "CREATION_DATE", "2024-01-02T00:00:00"),
        ("body/segment/metadata", "REF_FRAME", "ITRF2020"),
        ("body/segment/metadata", "TIME_SYSTEM", "TAI"),
        ("body/segment/metadata", "START_TIME", "2023-12-31T00:00:00"),
        ("body/segment/data/stateVector", "EPOCH", "2024-01-01T00:00:01"),
        ("body/segment/data/stateVector", "X", "9999"),
        ("body/segment/data/stateVector", "X_DOT", "9999"),
        ("body/segment/data/stateVector", "X_DDOT", "9999"),
        ("body/segment/data/covarianceMatrix", "EPOCH", "2024-01-01T00:00:01"),
        ("body/segment/data/covarianceMatrix", "COV_REF_FRAME", "EME2000"),
        ("body/segment/data/covarianceMatrix", "CX_X", "9999"),
        ("body/segment/data/covarianceMatrix", "CZ_DOT_Z_DOT", "9999"),
    ),
)
def test_xml_rejects_duplicate_fields(
    xml_message, path, field, value, conflicting, qualified, tmp_path
):
    source, _ = xml_message
    tree = ElementTree.parse(source)
    section = tree.findall(path)[-1]
    duplicate = deepcopy(section.find(field))
    if conflicting:
        duplicate.text = value
    section.append(duplicate)
    if qualified:
        for element in tree.iter():
            element.tag = f"{{urn:ccsds:schema:ndmxml}}{element.tag}"
        # A different namespace must not bypass the reader's local-name handling.
        duplicate.tag = f"{{urn:duplicate}}{field}"
    malformed = tmp_path / "duplicate.xml"
    tree.write(malformed, encoding="UTF-8", xml_declaration=True)
    output = tmp_path / "converted.oem"
    output.write_text("existing output")
    error = f"Duplicate field in {path.rsplit('/', 1)[-1]}: {field}"

    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.open(malformed)
    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.convert(malformed, output, "kvn")
    assert output.read_text() == "existing output"


@pytest.mark.parametrize("qualified", (False, True))
@pytest.mark.parametrize("compression", (None, "gzip", "bz2", "lzma"))
def test_xml_preserves_repeatable_elements(
    xml_message, qualified, compression, tmp_path
):
    source, expected = xml_message
    tree = ElementTree.parse(source)
    for section in tree.iter():
        if section.tag in ("header", "metadata", "stateVector", "covarianceMatrix"):
            for text in ("First comment", "Second comment"):
                ElementTree.SubElement(section, "COMMENT").text = text
    if qualified:
        for element in tree.iter():
            element.tag = f"{{urn:ccsds:schema:ndmxml}}{element.tag}"
    commented = tmp_path / "comments.xml"
    tree.write(commented, encoding="UTF-8", xml_declaration=True)

    actual = OrbitEphemerisMessage.open(commented)
    assert actual == expected
    assert len(actual.segments) == 2
    assert len(actual.states) == len(actual.covariances) == 6
    output = tmp_path / "output.xml"
    actual.save_as(output, file_format="xml", compression=compression)
    assert OrbitEphemerisMessage.open(output) == expected
