import gzip
from codecs import BOM_UTF8

import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage as OEM
from oem.components import State
from oem.tools import is_kvn


@pytest.mark.parametrize("prefix", [b"", BOM_UTF8], ids=["no-bom", "bom"])
@pytest.mark.parametrize("compressed", [False, True], ids=["plain", "gzip"])
def test_open_and_convert_utf8_xml(tmp_path, prefix, compressed):
    states = [
        State(
            Time(epoch, scale="utc"),
            "EME2000",
            "EARTH",
            [7000, y, 0],
            [0, 7.5, 0],
        )
        for epoch, y in [("2024-01-01T00:00:00", 0), ("2024-01-01T00:01:00", 450)]
    ]
    expected = OEM.from_states(
        states, object_name="TEST", object_id="2024-001A", originator="TEST"
    )
    xml = tmp_path / "reference.xml"
    expected.save_as(xml, file_format="xml")
    payload = prefix + xml.read_bytes()
    source = tmp_path / ("message.xml.gz" if compressed else "message.xml")
    source.write_bytes(gzip.compress(payload) if compressed else payload)

    assert not is_kvn(source)
    assert OEM.open(source) == expected

    converted = tmp_path / "converted.oem"
    OEM.convert(source, converted, "kvn")
    assert is_kvn(converted)
    assert OEM.open(converted) == expected
