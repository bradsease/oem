"""Read XML bytes using the encoding declared by the document."""

import bz2
import codecs
import gzip
import lzma
from io import BytesIO, StringIO

import numpy as np
import pytest
from astropy.time import Time
from defusedxml.common import EntitiesForbidden

from oem import OrbitEphemerisMessage
from oem.components import Covariance, State
from oem.parsers import parse_xml_oem
from oem.tools import is_kvn


@pytest.fixture
def xml_message(tmp_path):
    segments = []
    for minute in (0, 1):
        epochs = [
            Time(f"2024-01-01T00:{minute:02d}:{second:02d}", scale="utc")
            for second in (0, 10)
        ]
        message = OrbitEphemerisMessage.from_states(
            [
                State(epoch, "EME2000", "EARTH", [7000, 0, 0], [0, 7.5, 0], [0, 0, 0])
                for epoch in epochs
            ],
            covariances=[Covariance(epoch, "RTN", np.eye(6)) for epoch in epochs],
            object_name="SATELLITE",
            object_id="2024-001A",
            originator="Opérateur",
        )
        segments.extend(message.segments)
    message = OrbitEphemerisMessage.from_segments(segments, originator="Opérateur")
    source = tmp_path / "baseline.xml"
    message.save_as(source, file_format="xml")
    return source.read_text(encoding="utf-8"), message


@pytest.mark.parametrize("operation", ("open", "direct", "convert"))
@pytest.mark.parametrize("compression", (None, "gzip", "bz2", "lzma"))
@pytest.mark.parametrize("declaration", (False, True))
@pytest.mark.parametrize("encoding", ("utf-8", "utf-16-le", "utf-16-be"))
def test_xml_encoding(
    xml_message, encoding, declaration, compression, operation, tmp_path
):
    text, expected = xml_message
    text = text.split("\n", 1)[1]
    if declaration:
        xml_encoding = "UTF-8" if encoding == "utf-8" else "UTF-16"
        text = f'<?xml version="1.0" encoding="{xml_encoding}"?>\n' + text
    else:
        text = "\n\t<!-- leading comment -->\n" + text
    bom = {
        "utf-8": b"",
        "utf-16-le": codecs.BOM_UTF16_LE,
        "utf-16-be": codecs.BOM_UTF16_BE,
    }[encoding]
    payload = bom + text.encode(encoding)
    if compression is not None:
        payload = {"gzip": gzip, "bz2": bz2, "lzma": lzma}[compression].compress(
            payload
        )
    # Compression and XML detection must not depend on the file suffix.
    source = tmp_path / "encoded.oem"
    source.write_bytes(payload)

    if operation == "direct":
        actual = OrbitEphemerisMessage._from_xml_oem(source)
    elif operation == "convert":
        output = tmp_path / "converted.oem"
        OrbitEphemerisMessage.convert(source, output, "kvn")
        actual = OrbitEphemerisMessage.open(output)
    else:
        assert not is_kvn(source)
        actual = OrbitEphemerisMessage.open(source)

    assert actual == expected
    assert len(actual.segments) == 2
    assert len(actual.states) == len(actual.covariances) == 4
    assert all(segment.has_accel for segment in actual)


def test_xml_parser_accepts_text_and_binary_streams(xml_message):
    text, expected = xml_message

    for stream in (BytesIO(text.encode("utf-8")), StringIO(text)):
        actual = OrbitEphemerisMessage._from_raw_data(parse_xml_oem(stream))
        assert actual == expected


@pytest.mark.parametrize(
    "encoding, bom",
    (("utf-16-le", codecs.BOM_UTF16_LE), ("utf-16-be", codecs.BOM_UTF16_BE)),
)
def test_utf16_xml_entities_remain_forbidden(xml_message, encoding, bom, tmp_path):
    text, _ = xml_message
    text = (
        '<?xml version="1.0" encoding="UTF-16"?>\n'
        '<!DOCTYPE oem [<!ENTITY source "untrusted">]>\n' + text.split("\n", 1)[1]
    )
    source = tmp_path / "entity.xml"
    source.write_bytes(bom + text.encode(encoding))
    output = tmp_path / "converted.oem"
    output.write_text("existing output")

    with pytest.raises(EntitiesForbidden):
        OrbitEphemerisMessage.open(source)
    with pytest.raises(EntitiesForbidden):
        OrbitEphemerisMessage.convert(source, output, "kvn")
    assert output.read_text() == "existing output"
