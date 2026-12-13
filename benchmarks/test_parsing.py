from pathlib import Path
from xml.etree import ElementTree

import pytest

from oem import OrbitEphemerisMessage


def test_open_kvn(benchmark, real_oem_path):
    """Measure file I/O, KVN parsing, time conversion, and OEM construction."""
    benchmark(OrbitEphemerisMessage.open, real_oem_path)


def test_open_large_kvn(benchmark, tmp_path):
    """Load 100,000 states with full-width scientific notation."""
    sample = Path(__file__).parents[1] / "tests" / "samples" / "real" / "LEO_60s.oem"
    header, data = sample.read_text().split("META_STOP\n")
    vectors = [
        row.split(maxsplit=1)[1] for row in data.splitlines() if row[:1].isdigit()
    ]
    source = tmp_path / "large.oem"
    with source.open("w") as stream:
        stream.write(
            header.replace("13:00:00.000000", "12:16:39.990000") + "META_STOP\n"
        )
        for index in range(100_000):
            minute, second = divmod(index // 100, 60)
            epoch = f"2020-06-01T12:{minute:02}:{second:02}.{index % 100:02}0000"
            stream.write(f"{epoch} {vectors[index % len(vectors)]}\n")

    benchmark(OrbitEphemerisMessage.open, source)


def test_open_kvn_with_covariance(benchmark):
    """Measure KVN loading with two complete covariance matrices."""
    source = (
        Path(__file__).parents[1]
        / "tests"
        / "samples"
        / "v2_0"
        / "valid"
        / "sample02.oem"
    )
    benchmark(OrbitEphemerisMessage.open, source)


@pytest.mark.parametrize("has_acceleration", (False, True))
def test_open_xml(benchmark, real_oem, has_acceleration, tmp_path):
    """Measure XML loading with and without complete acceleration vectors."""
    source = tmp_path / "ephemeris.xml"
    real_oem.save_as(source, file_format="xml")
    tree = ElementTree.parse(source)
    for entry in tree.iter("stateVector"):
        for field in ("X_DDOT", "Y_DDOT", "Z_DDOT"):
            existing = entry.find(field)
            if existing is not None:
                entry.remove(existing)
            if has_acceleration:
                ElementTree.SubElement(entry, field).text = "0.001"
    tree.write(source, encoding="UTF-8", xml_declaration=True)

    loaded = benchmark(OrbitEphemerisMessage.open, source)
    assert all(segment.has_accel is has_acceleration for segment in loaded)
