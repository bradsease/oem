"""Test parsing sample OEMS."""

import glob
import gzip
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.components import Covariance, HeaderSection, State
from oem.tools import is_kvn

SAMPLE_DIR = Path(__file__).parent / "samples"
ACCELERATION_FIELDS = ("X_DDOT", "Y_DDOT", "Z_DDOT")

pytestmark = pytest.mark.filterwarnings("ignore:Unsupported TIME_SYSTEM 'abcd'")


def _get_test_files(version="*", validity="*"):
    samples = SAMPLE_DIR / version / validity / "*.oem*"
    return sorted([entry for entry in glob.glob(str(samples))])


@pytest.mark.parametrize("file_path", _get_test_files(validity="valid"))
def test_valid_samples(file_path):
    oem = OrbitEphemerisMessage.open(file_path)
    assert oem.span[0] <= oem.span[1]

    for segment in oem:
        if not segment.has_accel:
            for state in segment.states:
                assert state.acceleration is None
        for covariance in segment.covariances:
            assert covariance.matrix.shape == (6, 6)

        assert segment.useable_start_time in segment
        assert segment.useable_stop_time in segment
        assert len(oem.states) > 0
        assert len(oem.covariances) >= 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        written_oem_path = Path(tmp_dir) / "written.oem"
        fmt = "xml" if is_kvn(file_path) else "kvn"
        OrbitEphemerisMessage.convert(file_path, written_oem_path, fmt)
        written_oem = OrbitEphemerisMessage.open(written_oem_path)
        assert written_oem == oem


@pytest.mark.parametrize("file_path", _get_test_files(validity="invalid"))
def test_invalid_samples(file_path):
    with pytest.raises(Exception):
        OrbitEphemerisMessage.open(file_path)


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_epoch_batch_boundaries(tmp_path, file_format):
    sample = SAMPLE_DIR / "real" / "LEO_60s.oem"
    path = tmp_path / "large.oem"
    if file_format == "xml":
        OrbitEphemerisMessage.convert(sample, path, "xml")
        header, _, data = path.read_text().partition("<data>")
        header += "<data>"
        footer = "</data>" + data.split("</data>")[1]
        row = (
            "<stateVector><EPOCH>2020-153T12:00:00.{i:09d}</EPOCH>"
            "<Y>2</Y><X>{i}</X><Z>3</Z><X_DOT>4</X_DOT><Y_DOT>5</Y_DOT>"
            "<Z_DOT>6</Z_DOT><X_DDOT>7</X_DDOT><Y_DDOT>8</Y_DDOT>"
            "<Z_DDOT>9</Z_DDOT></stateVector>\n"
        )
    else:
        header = sample.read_text().split("META_STOP")[0] + "META_STOP\n"
        footer = ""
        row = "2020-153T12:00:00.{i:09d} {i} 2 3 4 5 6 7 8 9\n"
    rows = [row.format(i=i) for i in range(8193)]
    path.write_text(header + "".join(rows) + footer)
    states = OrbitEphemerisMessage.open(path).states
    assert len(states) == len(rows)
    for i in (4095, 4096, 8192):
        assert states[i].epoch == Time(f"2020-06-01T12:00:00.{i:09d}", scale="utc")
        np.testing.assert_array_equal(states[i].vector, [i, 2, 3, 4, 5, 6, 7, 8, 9])

    rows[4096] = rows[4095]
    path.write_text(header + "".join(rows) + footer)
    with pytest.raises(ValueError, match="Malformed data section"):
        OrbitEphemerisMessage.open(path)


@pytest.mark.parametrize(
    "prefix, separator, version_suffix",
    (
        ("", "=", ""),
        ("", " =", ""),
        ("", "= ", ""),
        ("\n   \n", " = ", ""),
        ("  ", " = ", ""),
        ("", " = ", "  "),
    ),
)
def test_kvn_assignment_whitespace(prefix, separator, version_suffix, tmp_path):
    sample = SAMPLE_DIR / "v2_0" / "valid" / "sample02.oem"
    expected = OrbitEphemerisMessage.open(sample)
    lines = sample.read_text().splitlines()
    for index, line in enumerate(lines):
        if "=" in line:
            key, value = line.split("=", 1)
            lines[index] = key.rstrip() + separator + value.lstrip()
    lines[0] += version_suffix
    source = tmp_path / "whitespace.oem"
    source.write_text(prefix + "\n".join(lines) + "\n")

    assert OrbitEphemerisMessage.open(source) == expected
    output = tmp_path / "converted.xml"
    OrbitEphemerisMessage.convert(source, output, "xml")
    assert OrbitEphemerisMessage.open(output) == expected


def test_kvn_requires_version_on_first_nonblank_line(tmp_path):
    source = tmp_path / "misplaced-version.oem"
    source.write_text("\n\nCOMMENT before version\nCCSDS_OEM_VERS = 2.0\n")
    with pytest.raises(ValueError, match="Error on line 3: OEM file must start"):
        OrbitEphemerisMessage.open(source)


@pytest.mark.parametrize("entry", ("BAD KEY=value", "ORIGINATOR=   "))
def test_kvn_invalid_assignment_after_leading_blanks(entry, tmp_path):
    source = tmp_path / "invalid.oem"
    source.write_text(f"\n\nCCSDS_OEM_VERS = 2.0\n{entry}\n")
    with pytest.raises(ValueError, match="Error on line 4: Invalid header entry"):
        OrbitEphemerisMessage.open(source)


def _kvn_covariance_text(row_count, complete_first, ending):
    source = (SAMPLE_DIR / "v2_0" / "valid" / "sample02.oem").read_text()
    preamble, covariance = source.split("COVARIANCE_START\n")
    first, second = covariance.split("COVARIANCE_STOP")[0].strip().split("\n\n")
    text = preamble + "COVARIANCE_START\n"
    if complete_first:
        text += first + "\n\n"
    # Keep EPOCH and COV_REF_FRAME, then the requested triangular rows.
    text += "\n".join(second.splitlines()[: 2 + row_count]) + "\n"
    # Blank lines and comments must not discard a pending covariance.
    text += "\nCOMMENT End of covariance data\n"
    if ending == "closed_metadata":
        text += "COVARIANCE_STOP\n"
    if ending in ("metadata", "closed_metadata"):
        text += "META_START\n" + preamble.split("META_START\n")[1].replace(
            "1996-12-", "1997-01-"
        )
    elif ending == "stop":
        text += "COVARIANCE_STOP\n"
    return text


@pytest.mark.parametrize("ending", ("stop", "eof", "metadata"))
@pytest.mark.parametrize("complete_first", (False, True))
@pytest.mark.parametrize("row_count", range(6))
def test_open_rejects_incomplete_kvn_covariance(
    row_count, complete_first, ending, tmp_path
):
    source = tmp_path / "incomplete.oem"
    text = _kvn_covariance_text(row_count, complete_first, ending)
    source.write_text(text)
    if ending == "metadata":
        line_number = text[: text.rindex("META_START")].count("\n") + 1
    else:
        line_number = len(text.splitlines())

    with pytest.raises(
        ValueError, match=f"Error on line {line_number}: Incomplete covariance"
    ):
        OrbitEphemerisMessage.open(source)


@pytest.mark.parametrize("ending", ("stop", "closed_metadata"))
@pytest.mark.parametrize("complete_first", (False, True))
def test_open_preserves_complete_kvn_covariances(complete_first, ending, tmp_path):
    source = tmp_path / "complete.oem"
    source.write_text(_kvn_covariance_text(6, complete_first, ending))
    expected = OrbitEphemerisMessage.open(
        SAMPLE_DIR / "v2_0" / "valid" / "sample02.oem"
    ).covariances

    actual = OrbitEphemerisMessage.open(source)

    assert len(actual.segments) == (2 if ending == "closed_metadata" else 1)
    assert actual.covariances == (expected if complete_first else expected[1:])

    output = tmp_path / "converted.xml"
    OrbitEphemerisMessage.convert(source, output, "xml")
    assert OrbitEphemerisMessage.open(output) == actual


@pytest.mark.parametrize("ending", ("eof", "metadata"))
@pytest.mark.parametrize("matrix_count", (0, 1, 2))
@pytest.mark.parametrize("compressed", (False, True))
def test_kvn_rejects_unclosed_covariance_block(
    ending, matrix_count, compressed, tmp_path
):
    text = _kvn_covariance_text(6, matrix_count == 2, ending)
    if matrix_count == 0:
        preamble, covariance = text.split("COVARIANCE_START\n")
        text = preamble + "COVARIANCE_START\n\nCOMMENT Empty covariance block\n"
        if ending == "metadata":
            text += "META_START\n" + covariance.split("META_START\n")[1]
    if ending == "metadata":
        line_number = text[: text.rindex("META_START")].count("\n") + 1
    else:
        line_number = len(text.splitlines())
    source = tmp_path / ("unclosed.oem.gz" if compressed else "unclosed.oem")
    source.write_bytes(gzip.compress(text.encode()) if compressed else text.encode())
    output = tmp_path / "converted.xml"
    output.write_text("existing output")
    error = f"Error on line {line_number}: Missing COVARIANCE_STOP"

    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.open(source)
    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.convert(source, output, "xml")

    assert output.read_text() == "existing output"


@pytest.mark.parametrize("ending", ("stop", "eof", "metadata"))
def test_convert_rejects_incomplete_kvn_covariance(ending, tmp_path):
    source = tmp_path / "incomplete.oem"
    source.write_text(_kvn_covariance_text(5, True, ending))
    output = tmp_path / "output.xml"
    output.write_text("existing output")

    with pytest.raises(ValueError, match="Incomplete covariance"):
        OrbitEphemerisMessage.convert(source, output, "xml")

    assert output.read_text() == "existing output"


@pytest.mark.parametrize("field", ("EPOCH", "COV_REF_FRAME"))
@pytest.mark.parametrize("conflicting", (False, True))
@pytest.mark.parametrize("matrix_index", (0, 1))
@pytest.mark.parametrize("frame_first", (False, True))
def test_kvn_rejects_duplicate_covariance_headers(
    field, conflicting, matrix_index, frame_first, tmp_path
):
    lines = _kvn_covariance_text(6, True, "stop").splitlines()
    if frame_first:
        indices = [i for i, line in enumerate(lines) if line.startswith("EPOCH")]
        for index in indices:
            lines[index], lines[index + 1] = lines[index + 1], lines[index]
    index = [i for i, line in enumerate(lines) if line.startswith(field)][matrix_index]
    duplicate = lines[index]
    if conflicting:
        value = "1996-12-20T00:00:00" if field == "EPOCH" else "RTN"
        duplicate = f"{field} = {value}"
    lines[index + 1 : index + 1] = ["", "COMMENT Between header fields", duplicate]
    source = tmp_path / "duplicate.oem"
    source.write_text("\n".join(lines) + "\n")
    output = tmp_path / "converted.xml"
    output.write_text("existing output")
    error = f"Error on line {index + 4}: Duplicate covariance header: {field}"

    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.open(source)
    with pytest.raises(ValueError, match=error):
        OrbitEphemerisMessage.convert(source, output, "xml")

    assert output.read_text() == "existing output"


@pytest.mark.parametrize(
    "frames",
    (
        (None, None),
        ("EME2000", None),
        (None, "RTN"),
        ("EME2000", "RTN"),
        ("RTN", "EME2000"),
    ),
)
def test_kvn_covariance_header_fields_reset_for_each_matrix(frames, tmp_path):
    sample = SAMPLE_DIR / "v2_0" / "valid" / "sample02.oem"
    expected = OrbitEphemerisMessage.open(sample).covariances
    lines = sample.read_text().splitlines()
    indices = [i for i, line in enumerate(lines) if line.startswith("COV_REF_FRAME")]
    for index, frame in zip(indices, frames):
        lines[index] = f"COV_REF_FRAME = {frame}" if frame else ""
    source = tmp_path / "frames.oem"
    source.write_text("\n".join(lines) + "\n")

    actual = OrbitEphemerisMessage.open(source)
    assert len(actual.covariances) == 2
    for covariance, original, frame in zip(actual.covariances, expected, frames):
        assert covariance.epoch == original.epoch
        assert covariance.frame == (frame or "EME2000")
        np.testing.assert_array_equal(covariance.matrix, original.matrix)

    output = tmp_path / "converted.xml"
    OrbitEphemerisMessage.convert(source, output, "xml")
    assert OrbitEphemerisMessage.open(output) == actual


@pytest.mark.parametrize("number_format", ("scientific", "fixed_cm"))
@pytest.mark.parametrize("file_path", _get_test_files(validity="valid"))
def test_convert(file_path, number_format):
    with tempfile.TemporaryDirectory() as tmp_dir:
        converted_xml_path = Path(tmp_dir) / "written.oem"
        OrbitEphemerisMessage.convert(
            file_path, converted_xml_path, "kvn", number_format=number_format
        )
        converted_xml = OrbitEphemerisMessage.open(converted_xml_path)

        converted_kvn_path = Path(tmp_dir) / "written.oem"
        OrbitEphemerisMessage.convert(
            converted_xml_path,
            converted_kvn_path,
            "xml",
            compression="gzip",
            number_format=number_format,
        )
        converted_kvn = OrbitEphemerisMessage.open(converted_kvn_path)

        assert converted_xml == converted_kvn


def test_compare():
    test_files = _get_test_files("v2_0", "valid")
    oem1 = OrbitEphemerisMessage.open(test_files[0])
    oem2 = OrbitEphemerisMessage.open(test_files[1])
    assert oem1 == oem1
    assert oem2 == oem2
    assert oem1 != oem2


@pytest.mark.parametrize("file_path", _get_test_files(validity="valid"))
def test_copy(file_path):
    oem1 = OrbitEphemerisMessage.open(file_path)
    oem2 = oem1.copy()
    assert oem1 is not oem2 and oem1 == oem2


@pytest.mark.parametrize("compression", ("gzip", "bz2", "lzma"))
def test_compression(compression):
    file_path = _get_test_files(validity="valid")[0]
    oem = OrbitEphemerisMessage.open(file_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        written_oem_path = Path(tmp_dir) / "written.oem"
        oem.save_as(written_oem_path, compression=compression)
        oem_readback = OrbitEphemerisMessage.open(written_oem_path)
        assert oem == oem_readback


@pytest.mark.parametrize("prefix", ("", "\n\t<!-- leading comment -->\n"))
def test_open_declaration_free_xml(prefix, tmp_path):
    source = Path(_get_test_files(validity="valid")[0])
    xml_path = tmp_path / "declaration-free.xml"
    OrbitEphemerisMessage.open(source).save_as(xml_path, file_format="xml")
    xml_path.write_text(prefix + xml_path.read_text().split("\n", 1)[1])

    assert OrbitEphemerisMessage.open(xml_path) == OrbitEphemerisMessage.open(source)


@pytest.mark.parametrize(
    ("source", "add_acceleration"),
    (
        (SAMPLE_DIR / "real" / "LEO_10s.oem", True),
        (SAMPLE_DIR / "v2_0" / "valid" / "sample02.oem", False),
    ),
)
def test_open_namespace_qualified_xml(source, add_acceleration, tmp_path):
    xml_path = tmp_path / "qualified.xml"
    oem = OrbitEphemerisMessage.open(source)
    oem.save_as(xml_path, file_format="xml")

    tree = ElementTree.parse(xml_path)
    if add_acceleration:
        for state_vector in tree.iter("stateVector"):
            for field in ("X_DDOT", "Y_DDOT", "Z_DDOT"):
                ElementTree.SubElement(state_vector, field).text = "0.0"

    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)
    expected = OrbitEphemerisMessage.open(xml_path)
    for element in tree.iter():
        element.tag = f"{{urn:ccsds:schema:ndmxml}}{element.tag}"
    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)

    actual = OrbitEphemerisMessage.open(xml_path)
    segment = next(iter(actual))
    assert actual == expected
    assert segment.has_accel is add_acceleration
    assert segment.has_covariance is bool(oem.covariances)


def _xml_acceleration_message(tmp_path):
    message = OrbitEphemerisMessage.from_states(
        [
            State(
                Time(f"2024-01-01T00:00:{second:02d}", scale="utc"),
                "EME2000",
                "EARTH",
                [7000, 7.5 * second, 0],
                [0, 7.5, 0],
                [-0.008, 0.001 * second, 0.002],
            )
            for second in (0, 10, 20)
        ],
        object_name="TEST",
        object_id="2024-001A",
        originator="TEST",
    )
    source = tmp_path / "acceleration.xml"
    message.save_as(source, file_format="xml")
    return source, message


@pytest.mark.parametrize("state_index", range(3))
@pytest.mark.parametrize(
    "fields",
    (
        (),
        ("X_DDOT",),
        ("Y_DDOT",),
        ("Z_DDOT",),
        ("X_DDOT", "Y_DDOT"),
        ("X_DDOT", "Z_DDOT"),
        ("Y_DDOT", "Z_DDOT"),
        ACCELERATION_FIELDS,
    ),
)
def test_xml_rejects_mixed_or_incomplete_acceleration(fields, state_index, tmp_path):
    source, _ = _xml_acceleration_message(tmp_path)
    tree = ElementTree.parse(source)
    other_fields = () if fields == ACCELERATION_FIELDS else ACCELERATION_FIELDS
    for index, entry in enumerate(tree.iter("stateVector")):
        retained = fields if index == state_index else other_fields
        for field in ACCELERATION_FIELDS:
            if field not in retained:
                entry.remove(entry.find(field))
    tree.write(source, encoding="UTF-8", xml_declaration=True)
    output = tmp_path / "converted.oem"
    output.write_text("existing output")

    with pytest.raises(ValueError, match="incomplete or inconsistent acceleration"):
        OrbitEphemerisMessage.open(source)
    with pytest.raises(ValueError, match="incomplete or inconsistent acceleration"):
        OrbitEphemerisMessage.convert(source, output, "kvn")

    assert output.read_text() == "existing output"


@pytest.mark.parametrize("has_acceleration", (False, True))
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_xml_preserves_uniform_acceleration(has_acceleration, file_format, tmp_path):
    source, expected = _xml_acceleration_message(tmp_path)
    if not has_acceleration:
        tree = ElementTree.parse(source)
        for entry in tree.iter("stateVector"):
            for field in ACCELERATION_FIELDS:
                entry.remove(entry.find(field))
        tree.write(source, encoding="UTF-8", xml_declaration=True)

    loaded = OrbitEphemerisMessage.open(source)
    output = tmp_path / f"converted.{file_format}"
    loaded.save_as(output, file_format=file_format)
    converted = OrbitEphemerisMessage.open(output)

    assert loaded == converted
    assert len(converted.states) == len(expected.states)
    for actual, original in zip(converted.states, expected.states):
        np.testing.assert_array_equal(actual.position, original.position)
        np.testing.assert_array_equal(actual.velocity, original.velocity)
        assert actual.has_accel is has_acceleration
        if has_acceleration:
            np.testing.assert_array_equal(actual.acceleration, original.acceleration)


def test_open_declaration_free_compressed_xml(tmp_path):
    source = Path(_get_test_files(validity="valid")[0])
    xml_path = tmp_path / "declaration-free.xml.gz"
    oem = OrbitEphemerisMessage.open(source)
    oem.save_as(xml_path, file_format="xml", compression="gzip")

    with gzip.open(xml_path, "rt") as compressed_file:
        contents = compressed_file.read().split("\n", 1)[1]
    with gzip.open(xml_path, "wt") as compressed_file:
        compressed_file.write(contents)

    assert OrbitEphemerisMessage.open(xml_path) == oem


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_save_as(file_format, tmp_path):
    oem = OrbitEphemerisMessage.open(_get_test_files(validity="valid")[0])
    output_path = tmp_path / f"output.{file_format}"
    oem.save_as(output_path, file_format=file_format)
    assert OrbitEphemerisMessage.open(output_path) == oem


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("number_format", ("scientific", "fixed_cm"))
def test_save_as_preserves_covariance_precision(file_format, number_format, tmp_path):
    epochs = Time(["2024-01-01T00:00:00", "2024-01-01T00:01:00"], scale="utc")
    states = [
        State(
            epoch,
            "EME2000",
            "EARTH",
            [7000.123456789, 0, 0],
            [0, 7.5123456789, 0],
            [-0.008123456789, 0, 0],
        )
        for epoch in epochs
    ]
    matrix = np.diag([1e-4, 4e-4, 9e-4, 1e-8, 4e-8, 9e-8])
    matrix[0, 3] = matrix[3, 0] = 8e-7
    covariances = [
        Covariance(epoch, frame, matrix)
        for epoch, frame in zip(epochs, ("EME2000", "RTN"))
    ]
    oem = OrbitEphemerisMessage.from_states(
        states,
        covariances=covariances,
        object_name="TEST",
        object_id="2024-001A",
        originator="TEST",
    )
    output_path = tmp_path / f"covariance.{file_format}"
    np.linalg.cholesky(matrix)

    oem.save_as(output_path, file_format=file_format, number_format=number_format)
    written = OrbitEphemerisMessage.open(output_path)

    assert len(written.covariances) == len(covariances)
    for actual, expected in zip(written.covariances, covariances):
        assert actual.epoch == expected.epoch
        assert actual.frame == expected.frame
        np.testing.assert_allclose(actual.matrix, matrix, rtol=1e-14, atol=0)
        np.linalg.cholesky(actual.matrix)

    state_format = ".6f" if number_format == "fixed_cm" else ".14e"
    for actual, expected in zip(written.states, states):
        np.testing.assert_array_equal(
            actual.vector,
            [float(format(value, state_format)) for value in expected.vector],
        )


@pytest.mark.parametrize(
    "field, value",
    (("CLASSIFICATION", "UNCLASSIFIED"), ("MESSAGE_ID", "OEM-TEST")),
)
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_v3_header_fields_round_trip(field, value, file_format, tmp_path):
    oem = OrbitEphemerisMessage.open(_get_test_files("v3_0", "valid")[0])
    oem.header[field] = value
    output_path = tmp_path / f"output.{file_format}"

    oem.save_as(output_path, file_format=file_format)

    assert OrbitEphemerisMessage.open(output_path).header[field] == value


@pytest.mark.parametrize("field", ("CLASSIFICATION", "MESSAGE_ID"))
@pytest.mark.parametrize("version", ("1.0", "2.0"))
def test_v3_header_fields_rejected_in_earlier_versions(field, version):
    with pytest.raises(
        ValueError, match=f"Header keyword '{field}' not supported in OEM v{version}"
    ):
        HeaderSection(
            {
                "CCSDS_OEM_VERS": version,
                "CREATION_DATE": "2024-01-01T00:00:00",
                "ORIGINATOR": "TEST",
                field: "value",
            }
        )


def test_save_as_invalid_file_format_preserves_existing_file(tmp_path):
    oem = OrbitEphemerisMessage.open(_get_test_files(validity="valid")[0])
    output_path = tmp_path / "output.oem"
    output_path.write_text("existing output")

    with pytest.raises(ValueError, match="Unrecognized file type"):
        oem.save_as(output_path, file_format="unsupported")

    assert output_path.read_text() == "existing output"
