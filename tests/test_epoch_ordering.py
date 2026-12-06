"""Check state ordering by instant rather than timestamp spelling."""

from xml.etree import ElementTree

import numpy as np
import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.components import State
from oem.tools import _require_increasing_epochs


def _write_message(tmp_path, file_format, epochs):
    message = OrbitEphemerisMessage.from_states(
        [
            State(
                Time(f"2025-01-01T00:00:{index:02d}", scale="utc"),
                "EME2000",
                "EARTH",
                [7000, index, 0],
                [0, 7.5, 0],
            )
            for index in range(len(epochs))
        ],
        object_name="TEST",
        object_id="2025-001A",
        originator="TEST",
    )
    source = tmp_path / f"input.{file_format}"
    message.save_as(source, file_format=file_format)
    if file_format == "xml":
        tree = ElementTree.parse(source)
        for entry, epoch in zip(tree.iter("EPOCH"), epochs):
            entry.text = epoch
        tree.write(source, encoding="UTF-8", xml_declaration=True)
    else:
        preamble, data = source.read_text().split("META_STOP\n")
        rows = data.strip().splitlines()
        source.write_text(
            preamble
            + "META_STOP\n"
            + "\n".join(
                epoch + " " + row.split(" ", 1)[1] for epoch, row in zip(epochs, rows)
            )
            + "\n"
        )
    return source


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("date", ("2025-01-01", "2025-001"))
@pytest.mark.parametrize(
    "seconds",
    (
        ("00Z", "00.5Z"),
        ("00.1Z", "00.12Z"),
        ("00", "00.5Z"),
        ("00Z",),
    ),
)
def test_open_preserves_chronological_epochs(tmp_path, file_format, date, seconds):
    epochs = [f"{date}T00:00:{second}" for second in seconds]
    source = _write_message(tmp_path, file_format, epochs)

    message = OrbitEphemerisMessage.open(source)

    expected = Time(
        [f"2025-01-01T00:00:{second.rstrip('Z')}" for second in seconds],
        scale="utc",
    )
    assert [state.epoch for state in message.states] == list(expected)
    for index, state in enumerate(message.states):
        np.testing.assert_array_equal(state.position, [7000, index, 0])
        np.testing.assert_array_equal(state.velocity, [0, 7.5, 0])

    output_format = "xml" if file_format == "kvn" else "kvn"
    output = tmp_path / f"converted.{output_format}"
    OrbitEphemerisMessage.convert(source, output, output_format)
    assert OrbitEphemerisMessage.open(output) == message


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("date", ("2025-01-01", "2025-001"))
def test_open_preserves_nanosecond_epoch_order(tmp_path, file_format, date):
    source = _write_message(
        tmp_path,
        file_format,
        (f"{date}T00:00:00Z", f"{date}T00:00:00.000000001Z"),
    )

    message = OrbitEphemerisMessage.open(source)

    assert [state.epoch for state in message.states] == list(
        Time(
            ("2025-01-01T00:00:00", "2025-01-01T00:00:00.000000001"),
            scale="utc",
        )
    )


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("date", ("2025-01-01", "2025-001"))
@pytest.mark.parametrize(
    "seconds",
    (
        ("00.5Z", "00Z"),
        ("00.12Z", "00.1Z"),
        ("00Z", "00.0Z"),
        ("00.0Z", "00Z"),
        ("00.1Z", "00.10Z"),
        ("00.10Z", "00.1Z"),
        ("00Z", "00Z"),
    ),
)
def test_open_rejects_non_increasing_epochs(tmp_path, file_format, date, seconds):
    epochs = [f"{date}T00:00:{second}" for second in seconds]
    source = _write_message(tmp_path, file_format, epochs)
    output = tmp_path / "existing-output"
    output.write_text("existing output")

    with pytest.raises(ValueError, match="Malformed data section"):
        OrbitEphemerisMessage.open(source)
    with pytest.raises(ValueError, match="Malformed data section"):
        OrbitEphemerisMessage.convert(source, output, "kvn")

    assert output.read_text() == "existing output"


@pytest.mark.parametrize(
    "operation", ("open", "convert", "from_states", "from_segments")
)
def test_workflows_check_epoch_order_once(tmp_path, monkeypatch, operation):
    source = _write_message(
        tmp_path, "kvn", ("2025-01-01T00:00:00", "2025-01-01T00:00:01")
    )
    message = OrbitEphemerisMessage.open(source)
    calls = []

    def track_check(epochs):
        calls.append(len(epochs))
        _require_increasing_epochs(epochs)

    monkeypatch.setattr(
        "oem.components.segment._require_increasing_epochs", track_check
    )
    monkeypatch.setattr("oem.interface._require_increasing_epochs", track_check)

    if operation == "open":
        OrbitEphemerisMessage.open(source)
    elif operation == "convert":
        OrbitEphemerisMessage.convert(source, tmp_path / "converted.xml", "xml")
    elif operation == "from_states":
        OrbitEphemerisMessage.from_states(
            message.states,
            object_name="TEST",
            object_id="2025-001A",
            originator="TEST",
        )
    else:
        OrbitEphemerisMessage.from_segments(message.segments, originator="TEST")

    assert calls == [2]
