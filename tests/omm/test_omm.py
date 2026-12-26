from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.time import Time
from sgp4.api import Satrec
from sgp4.omm import initialize

from oem.omm import OrbitMeanElementsMessage
from oem.omm.fields import COVARIANCE_COMPONENTS
from oem.tools import format_epoch

SAMPLE_CASE_DIR = Path(__file__).parent / "samples"
SAMPLE_DIR = SAMPLE_CASE_DIR / "v3_0" / "valid"
V2_SAMPLE_DIR = SAMPLE_CASE_DIR / "v2_0" / "valid"
GLO_OPS_SAMPLE_DIR = SAMPLE_CASE_DIR / "real"


def _sample_cases(validity):
    return sorted(SAMPLE_CASE_DIR.glob(f"v*_0/{validity}/*"))


def _glo_ops_files():
    return sorted(GLO_OPS_SAMPLE_DIR.glob("*/*.*"))


@pytest.fixture
def omm():
    return OrbitMeanElementsMessage.open(SAMPLE_DIR / "sample.omm")


@pytest.fixture
def omm_v2():
    return OrbitMeanElementsMessage.open(V2_SAMPLE_DIR / "sample.omm")


def _parts(omm):
    return (
        omm.header._fields.copy(),
        omm.metadata._fields.copy(),
        omm.data._fields.copy(),
    )


def test_open_kvn(omm):
    assert omm.version == "3.0"
    assert omm.header["CLASSIFICATION"] == "CUI"
    assert omm.header["MESSAGE_ID"] == "ISS-TEST"
    assert omm.metadata["OBJECT_ID"] == "1998-067A"
    assert omm.data["MEAN_MOTION"] == 15.50103472
    assert omm.data["MASS"] == 419725.0
    assert omm.data["NORAD_CAT_ID"] == 25544
    assert omm.data["USER_DEFINED_SOURCE"] == "test fixture"
    assert omm.epoch == Time("2019-12-09T16:38:29.363424", scale="utc")


def test_open_xml_matches_kvn(omm):
    assert OrbitMeanElementsMessage.open(SAMPLE_DIR / "sample.xml") == omm


@pytest.mark.parametrize("prefix", ("", "\n<!-- leading comment -->\n"))
def test_open_declaration_free_xml(omm, tmp_path, prefix):
    source = SAMPLE_DIR / "sample.xml"
    output = tmp_path / "declaration-free.xml"
    output.write_text(prefix + source.read_text().split("\n", 1)[1])
    assert OrbitMeanElementsMessage.open(output) == omm


def test_open_v2_kvn(omm_v2):
    assert omm_v2.version == "2.0"
    assert omm_v2.header["ORIGINATOR"] == "TEST"
    assert omm_v2.metadata["MEAN_ELEMENT_THEORY"] == "SGP/SGP4"
    assert omm_v2.data["BSTAR"] == 3.8792e-05


def test_open_v2_xml_matches_kvn(omm_v2):
    assert OrbitMeanElementsMessage.open(V2_SAMPLE_DIR / "sample.xml") == omm_v2


def test_kvn_unit_annotations_are_discarded(tmp_path):
    source = SAMPLE_DIR / "comments-and-units.omm"
    annotated = OrbitMeanElementsMessage.open(source)

    assert annotated.data._fields["MEAN_MOTION"] == "15.0"
    assert annotated.data._fields["INCLINATION"] == "98.0"
    assert annotated.data._fields["BSTAR"] == "0.00001"

    output = tmp_path / "output.omm"
    annotated.save_as(output)
    text = output.read_text()
    assert "MEAN_MOTION = 15.0\n" in text
    assert "[" not in text


def test_kvn_unit_annotations_preserve_numeric_spelling(omm):
    assert omm.data._fields["MEAN_MOTION"] == "15.50103472000000"
    assert omm.data._fields["MASS"] == "419725.0"


def test_kvn_to_xml_writes_unannotated_numeric_text(tmp_path):
    annotated = OrbitMeanElementsMessage.open(SAMPLE_DIR / "comments-and-units.omm")
    output = tmp_path / "output.xml"
    annotated.save_as(output, file_format="xml")

    text = output.read_text()
    assert "<MEAN_MOTION>15.0</MEAN_MOTION>" in text
    assert "[rev/day]" not in text
    assert " units=" not in text


def test_xml_units_are_discarded_on_xml_output(tmp_path):
    source = SAMPLE_DIR / "sample.xml"
    parsed = OrbitMeanElementsMessage.open(source)
    output = tmp_path / "output.xml"
    parsed.save_as(output, file_format="xml")

    assert parsed.data._fields["MASS"] == "419725.0"
    assert " units=" not in output.read_text()


@pytest.mark.parametrize(
    "field, value, unit",
    (
        ("SEMI_MAJOR_AXIS", "7.0000e3", "km"),
        ("MASS", "1.00e2", "kg"),
        ("BTERM", "1.0e-2", "m**2/kg"),
        ("AGOM", "1.0e-3", "m**2/kg"),
        ("CX_X", "1.0", "km**2"),
        ("CX_DOT_X", "2.0", "km**2/s"),
        ("CX_DOT_X_DOT", "3.0", "km**2/s**2"),
    ),
)
def test_canonical_unit_annotations_are_discarded_on_mutation(omm, field, value, unit):
    omm.data[field] = f"{value} [{unit}]"
    assert omm.data._fields[field] == value


@pytest.mark.parametrize(
    "field, value, message",
    (
        ("MEAN_MOTION", "15.0[rev/day]", "Invalid unit annotation"),
        ("MEAN_MOTION", "15.0 [REV/DAY]", r"expected \[rev/day\]"),
        ("ECCENTRICITY", "0.001 [1]", "not allowed"),
        ("NORAD_CAT_ID", "25544 [1]", "not allowed"),
        ("CLASSIFICATION_TYPE", "U [1]", "not allowed"),
        ("COV_REF_FRAME", "TEME [1]", "not allowed"),
    ),
)
def test_invalid_kvn_unit_annotations_are_rejected(tmp_path, field, value, message):
    lines = (SAMPLE_DIR / "comments-and-units.omm").read_text().splitlines()
    prefix = f"{field} = "
    for index, line in enumerate(lines):
        if line.startswith(prefix):
            lines[index] = prefix + value
            break
    else:
        lines.append(prefix + value)
    source = tmp_path / "invalid.omm"
    source.write_text("\n".join(lines) + "\n")

    with pytest.raises(ValueError, match=message):
        OrbitMeanElementsMessage.open(source)


def test_copy_keeps_units_discarded_and_unrelated_brackets(omm):
    omm.data["MEAN_MOTION"] = "1.5000e1 [rev/day]"
    omm.data["USER_DEFINED_NOTE"] = "value [as supplied]"

    copied = omm.copy()

    assert copied.data._fields["MEAN_MOTION"] == "1.5000e1"
    assert copied.data._fields["USER_DEFINED_NOTE"] == "value [as supplied]"


@pytest.mark.parametrize("file_path", _sample_cases("valid"))
def test_valid_sample_cases(file_path):
    omm = OrbitMeanElementsMessage.open(file_path)
    assert omm.version == file_path.parents[1].name[1:].replace("_", ".")


@pytest.mark.parametrize("file_path", _sample_cases("invalid"))
def test_invalid_sample_cases(file_path):
    with pytest.raises((KeyError, ValueError)):
        OrbitMeanElementsMessage.open(file_path)


@pytest.mark.parametrize("file_path", _glo_ops_files())
def test_glo_ops_real_samples(file_path):
    omm = OrbitMeanElementsMessage.open(file_path)
    assert omm.version == "2.0"
    assert omm.header["CREATION_DATE"] == ""
    assert omm.header["ORIGINATOR"] == ""
    assert omm.data["NORAD_CAT_ID"] == int(file_path.stem)


def test_glo_ops_real_samples_contain_matching_kvn_and_xml_messages():
    kvn_ids = {file_path.stem for file_path in (GLO_OPS_SAMPLE_DIR / "kvn").glob("*")}
    xml_ids = {file_path.stem for file_path in (GLO_OPS_SAMPLE_DIR / "xml").glob("*")}
    assert len(kvn_ids) == 28
    assert kvn_ids == xml_ids


def test_copy_is_equal_and_independent(omm):
    copied = omm.copy()
    assert copied == omm
    copied.data["USER_DEFINED_SOURCE"] = "copy"
    assert copied is not omm
    assert copied != omm
    assert omm.data["USER_DEFINED_SOURCE"] == "test fixture"


@pytest.mark.parametrize("fixture", ("omm", "omm_v2"))
@pytest.mark.parametrize("scale", ("utc", "tai", "tt"))
@pytest.mark.parametrize("time_format", ("isot", "yday", "jd", "mjd"))
def test_epoch_time_assignment_preserves_instant(request, fixture, scale, time_format):
    source = request.getfixturevalue(fixture)
    candidate = source.copy()
    supplied = Time(getattr(source.epoch, scale), format=time_format, precision=3)
    expected = source.at(source.epoch, frame="TEME")

    candidate.data["EPOCH"] = supplied

    assert candidate.data._fields["EPOCH"] == source.data._fields["EPOCH"]
    assert abs((candidate.epoch - source.epoch).sec) < 1e-6
    actual = candidate.at(source.epoch, frame="TEME")
    np.testing.assert_allclose(actual.position, expected.position, rtol=0, atol=1e-9)
    np.testing.assert_allclose(actual.velocity, expected.velocity, rtol=0, atol=1e-12)
    assert supplied.scale == scale
    assert supplied.format == time_format
    assert supplied.precision == 3


@pytest.mark.parametrize("scale", ("tai", "tt"))
def test_epoch_time_assignment_uses_declared_time_system(omm, scale):
    header, metadata, data = _parts(omm)
    metadata["TIME_SYSTEM"] = scale.upper()
    metadata["MEAN_ELEMENT_THEORY"] = "OTHER"
    data["EPOCH"] = format_epoch(getattr(omm.epoch, scale))
    candidate = OrbitMeanElementsMessage(header, metadata, data)

    candidate.data["EPOCH"] = Time(omm.epoch, format="jd")

    assert candidate.epoch.scale == scale
    assert candidate.data._fields["EPOCH"] == data["EPOCH"]
    assert abs((candidate.epoch - omm.epoch).sec) < 1e-6


@pytest.mark.parametrize("fixture", ("omm", "omm_v2"))
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("compression", (None, "gzip", "bz2", "lzma"))
def test_epoch_time_assignment_round_trip(
    request, fixture, tmp_path, file_format, compression
):
    source = request.getfixturevalue(fixture)
    candidate = source.copy()
    candidate.data["EPOCH"] = Time(source.epoch.tai, format="jd")
    output = tmp_path / f"epoch.{file_format}"
    candidate.save_as(output, file_format=file_format, compression=compression)

    restored = OrbitMeanElementsMessage.open(output)

    assert restored == source
    assert abs((restored.epoch - source.epoch).sec) < 1e-6


def test_epoch_time_assignment_rejects_array_without_mutation(omm):
    original = omm.data._fields.copy()

    with pytest.raises(TypeError, match="scalar astropy.time.Time"):
        omm.data["EPOCH"] = Time([omm.epoch])

    assert omm.data._fields == original


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_save_and_open(omm, tmp_path, file_format):
    output_path = tmp_path / f"output.{file_format}"
    omm.save_as(output_path, file_format=file_format)
    assert OrbitMeanElementsMessage.open(output_path) == omm


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("suffix", ("START", "STOP"))
@pytest.mark.parametrize(
    "section, field",
    (
        ("header", "ORIGINATOR"),
        ("metadata", "OBJECT_NAME"),
        ("data", "USER_DEFINED_EVENT"),
    ),
)
def test_string_values_with_delimiter_suffix_round_trip(
    omm, tmp_path, file_format, suffix, section, field
):
    getattr(omm, section)[field] = f"MANEUVER_{suffix}"
    output_path = tmp_path / f"output.{file_format}"
    omm.save_as(output_path, file_format=file_format)
    assert OrbitMeanElementsMessage.open(output_path) == omm


@pytest.mark.parametrize(
    "delimiter", ("META_START", "META_STOP", "COVARIANCE_START", "COVARIANCE_STOP")
)
def test_kvn_rejects_section_delimiters(tmp_path, delimiter):
    source = tmp_path / "invalid.omm"
    source.write_text((SAMPLE_DIR / "sample.omm").read_text() + f"\n{delimiter}\n")
    with pytest.raises(ValueError, match=f"Invalid OMM delimiter .*: {delimiter}"):
        OrbitMeanElementsMessage.open(source)


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_v2_save_and_open(omm_v2, tmp_path, file_format):
    output_path = tmp_path / f"output.{file_format}"
    omm_v2.save_as(output_path, file_format=file_format)
    assert OrbitMeanElementsMessage.open(output_path) == omm_v2
    output = output_path.read_text()
    for field in ("CLASSIFICATION", "MESSAGE_ID", "BTERM", "AGOM"):
        assert f"{field} = " not in output
        assert f"<{field}>" not in output


def test_kvn_output_uses_no_section_delimiters(omm, tmp_path):
    output_path = tmp_path / "output.omm"
    omm.save_as(output_path)
    output = output_path.read_text()
    assert "META_START" not in output
    assert "COVARIANCE_START" not in output


def test_save_as_invalid_file_format_preserves_existing_file(omm, tmp_path):
    output_path = tmp_path / "output.omm"
    output_path.write_text("existing output")

    with pytest.raises(ValueError, match="Unrecognized file type"):
        omm.save_as(output_path, file_format="unsupported")

    assert output_path.read_text() == "existing output"


def test_convert_and_compress(omm, tmp_path):
    source = tmp_path / "source.omm"
    output = tmp_path / "output.xml.gz"
    omm.save_as(source)
    OrbitMeanElementsMessage.convert(source, output, "xml", compression="gzip")
    assert OrbitMeanElementsMessage.open(output) == omm


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_complete_covariance_round_trip(omm, tmp_path, file_format):
    omm.data["COV_REF_FRAME"] = "TEME"
    for index, key in enumerate(COVARIANCE_COMPONENTS, start=1):
        omm.data[key] = str(index)
    output = tmp_path / f"covariance.{file_format}"
    omm.save_as(output, file_format=file_format)
    assert OrbitMeanElementsMessage.open(output) == omm


def test_rejects_incomplete_covariance(omm):
    header, metadata, data = _parts(omm)
    data["CX_X"] = "1.0"
    with pytest.raises(ValueError, match="All covariance"):
        OrbitMeanElementsMessage(header, metadata, data)


def test_optional_tle_fields_are_not_required(omm):
    header, metadata, data = _parts(omm)
    for key in (
        "EPHEMERIS_TYPE",
        "CLASSIFICATION_TYPE",
        "ELEMENT_SET_NO",
        "REV_AT_EPOCH",
    ):
        data.pop(key)
    assert (
        OrbitMeanElementsMessage(header, metadata, data).data["NORAD_CAT_ID"] == 25544
    )


def test_sgp4_xp_uses_bterm_and_agom(omm):
    header, metadata, data = _parts(omm)
    metadata["MEAN_ELEMENT_THEORY"] = "SGP4-XP"
    data.pop("BSTAR")
    data.pop("MEAN_MOTION_DDOT")
    data["BTERM"] = "0.01"
    data["AGOM"] = "0.001"
    xp_omm = OrbitMeanElementsMessage(header, metadata, data)
    assert xp_omm.data["BTERM"] == 0.01
    assert xp_omm.data["AGOM"] == 0.001


def test_at_matches_sgp4(omm):
    epoch = omm.epoch + 600 * u.s
    fields = omm.data._fields.copy()
    fields["OBJECT_ID"] = omm.metadata["OBJECT_ID"]
    fields["MEAN_MOTION"] = str(omm.data["MEAN_MOTION"])
    fields["MASS"] = str(omm.data["MASS"])
    fields["EPOCH"] = format_epoch(omm.epoch)
    satellite = Satrec()
    initialize(satellite, fields)
    error, position, velocity = satellite.sgp4(epoch.utc.jd1, epoch.utc.jd2)

    state = omm.at(epoch, frame="TEME")

    assert error == 0
    assert state.epoch == epoch
    assert state.frame == "TEME"
    assert state.center == "EARTH"
    np.testing.assert_allclose(state.position, position)
    np.testing.assert_allclose(state.velocity, velocity)


def _leap_day_omm(timestamp):
    fields = {
        "OBJECT_ID": "1998-067A",
        "MEAN_MOTION": "15.50103472",
        "ECCENTRICITY": "0.0007417",
        "INCLINATION": "51.6439",
        "RA_OF_ASC_NODE": "211.2001",
        "ARG_OF_PERICENTER": "17.6667",
        "MEAN_ANOMALY": "85.6398",
        "EPHEMERIS_TYPE": "0",
        "CLASSIFICATION_TYPE": "U",
        "NORAD_CAT_ID": "25544",
        "ELEMENT_SET_NO": "999",
        "REV_AT_EPOCH": "20248",
        "BSTAR": "3.8792e-05",
        "MEAN_MOTION_DOT": "1.764e-05",
        "MEAN_MOTION_DDOT": "0",
        "EPOCH": timestamp + ".000000",
    }
    return (
        OrbitMeanElementsMessage(
            {
                "CCSDS_OMM_VERS": "3.0",
                "CREATION_DATE": timestamp,
                "ORIGINATOR": "TEST",
            },
            {
                "OBJECT_NAME": "SYNTHETIC ISS-LIKE",
                "OBJECT_ID": fields["OBJECT_ID"],
                "CENTER_NAME": "EARTH",
                "REF_FRAME": "TEME",
                "TIME_SYSTEM": "UTC",
                "MEAN_ELEMENT_THEORY": "SGP4",
            },
            {key: value for key, value in fields.items() if key != "OBJECT_ID"},
        ),
        fields,
    )


@pytest.mark.parametrize(
    "timestamp",
    [
        "2016-12-30T12:00:00",
        "2016-12-31T00:00:00",
        "2016-12-31T12:00:00",
        "2016-12-31T23:59:59",
        "2017-01-01T00:00:00",
    ],
)
def test_at_matches_zero_elapsed_at_element_epoch_on_leap_second_day(timestamp):
    from sgp4.api import jday

    omm, fields = _leap_day_omm(timestamp)
    epoch = Time(timestamp, scale="utc")

    satellite = Satrec()
    initialize(satellite, fields)
    error, zero_elapsed, _ = satellite.sgp4_tsince(0)
    assert error == 0
    parts = epoch.utc.to_value("ymdhms")
    jd, fraction = jday(
        parts.year, parts.month, parts.day, parts.hour, parts.minute, parts.second
    )
    error, expected, _ = satellite.sgp4(jd, fraction)
    assert error == 0
    np.testing.assert_allclose(expected, zero_elapsed, atol=1e-6, rtol=0)

    state = omm.at(epoch, frame="TEME")
    converted = omm.to_oem(epoch, epoch + 120 * u.s, 30, frame="TEME")
    assert np.linalg.norm(state.position - expected) < 1e-6
    assert np.linalg.norm(converted.states[0].position - expected) < 1e-6


def _tsince_state(fields, minutes):
    satellite = Satrec()
    initialize(satellite, fields)
    error, position, _ = satellite.sgp4_tsince(minutes)
    assert error == 0
    return np.array(position)


def test_at_uses_elapsed_time_across_leap_second():
    omm, fields = _leap_day_omm("2016-12-31T12:00:00")
    # 2016-12-31T12:00:00 to 2017-01-01T12:00:00 is 86,401 elapsed seconds.
    epoch = Time("2017-01-01T12:00:00", scale="utc")
    expected = _tsince_state(fields, 86401 / 60)
    state = omm.at(epoch, frame="TEME")
    assert np.linalg.norm(state.position - expected) < 1e-6


def test_at_zero_elapsed_at_element_epoch():
    omm, fields = _leap_day_omm("2016-12-31T12:00:00")
    state = omm.at(Time("2016-12-31T12:00:00", scale="utc"), frame="TEME")
    assert np.linalg.norm(state.position - _tsince_state(fields, 0)) < 1e-6


def test_at_distinct_states_inside_leap_second_and_midnight():
    omm, fields = _leap_day_omm("2016-12-31T23:59:00")
    inside = Time("2016-12-31T23:59:60.0", scale="utc")
    after = Time("2017-01-01T00:00:00", scale="utc")
    p_inside = omm.at(inside, frame="TEME").position
    p_after = omm.at(after, frame="TEME").position
    assert np.linalg.norm(p_inside - _tsince_state(fields, 1.0)) < 1e-6
    assert np.linalg.norm(p_after - _tsince_state(fields, 61 / 60)) < 1e-6
    assert np.linalg.norm(p_after - p_inside) > 1.0


def test_to_oem_is_continuous_through_leap_second_and_matches_at():
    omm, fields = _leap_day_omm("2016-12-31T23:59:00")
    start = Time("2016-12-31T23:59:58", scale="utc")
    stop = Time("2017-01-01T00:00:02", scale="utc")
    converted = omm.to_oem(start, stop, 1, frame="TEME")
    states = list(converted.states)
    assert len(states) == 6
    positions = np.array([state.position for state in states])
    # 7.6 km/s orbital speed: one-second spacing, no repeated or backward state
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert np.all(steps > 7.0) and np.all(steps < 8.5)
    for state in states:
        direct = omm.at(state.epoch, frame="TEME")
        assert np.linalg.norm(direct.position - state.position) < 1e-6


@pytest.mark.parametrize("version", ("2.0", "3.0"))
@pytest.mark.parametrize("fraction", ("000000", "500000"))
@pytest.mark.parametrize("file_format", (None, "kvn", "xml"))
@pytest.mark.parametrize("mean_motion", ("15.50103472", "1.0027"))
def test_leap_second_element_epoch(
    version, fraction, file_format, mean_motion, tmp_path
):
    source, fields = _leap_day_omm("2016-12-31T23:59:60")
    header, metadata, data = _parts(source)
    header["CCSDS_OMM_VERS"] = version
    data["EPOCH"] = f"2016-12-31T23:59:60.{fraction}"
    data["MEAN_MOTION"] = mean_motion
    omm = OrbitMeanElementsMessage(header, metadata, data)
    if file_format:
        path = tmp_path / f"leap-second.{file_format}"
        omm.save_as(path, file_format=file_format)
        omm = OrbitMeanElementsMessage.open(path)
    original = omm.copy()
    element_epoch = omm.epoch

    # Uniform calendar time maps second 60 to the following midnight for
    # SGP4 initialization only. Propagation must start at the real UTC epoch.
    fields["EPOCH"] = f"2017-01-01T00:00:00.{fraction}"
    fields["MEAN_MOTION"] = mean_motion
    reference = Satrec()
    initialize(reference, fields)

    start = element_epoch - 1 * u.s
    stop = element_epoch + 2 * u.s
    converted = omm.to_oem(start, stop, 0.5, frame="TEME")
    assert len(converted.states) == 7
    for index, state in enumerate(converted.states):
        seconds = -1 + index * 0.5
        assert abs((state.epoch - element_epoch).to_value(u.s) - seconds) < 1e-9
        error, position, velocity = reference.sgp4_tsince(seconds / 60)
        assert error == 0
        direct = omm.at(state.epoch, frame="TEME")
        equivalent = omm.at(state.epoch.tai, frame="TEME")
        for actual in (state, direct, equivalent):
            np.testing.assert_allclose(actual.position, position, atol=1e-8, rtol=0)
            np.testing.assert_allclose(actual.velocity, velocity, atol=1e-11, rtol=0)
    assert omm == original
    assert omm.data._fields == original.data._fields


def test_at_defaults_to_icrf(omm):
    assert omm.at(omm.epoch).frame == "ICRF"


def test_at_equivalent_time_scales_preserves_epoch(omm):
    utc_epoch = omm.epoch + 600 * u.s
    tt_epoch = utc_epoch.tt

    utc_state = omm.at(utc_epoch, frame="TEME")
    tt_state = omm.at(tt_epoch, frame="TEME")

    assert tt_state.epoch is tt_epoch
    np.testing.assert_allclose(tt_state.position, utc_state.position)
    np.testing.assert_allclose(tt_state.velocity, utc_state.velocity)


def test_to_oem_rejects_unsupported_frame(omm):
    with pytest.raises(ValueError, match="Unsupported frame"):
        omm.to_oem(omm.epoch, omm.epoch + 600 * u.s, 600, frame="INVALID")


def test_to_oem_reports_first_propagation_error(omm):
    # Exaggerated drag gives success at epoch, decay at day 5, and invalid
    # eccentricity at day 10.
    omm.data["BSTAR"] = 0.1
    with pytest.raises(ValueError, match="satellite has decayed"):
        omm.to_oem(omm.epoch, omm.epoch + 10 * u.day, (5 * u.day).to_value(u.s), "TEME")


def test_to_oem_requires_sgp4_mean_element_theory(omm):
    header, metadata, data = _parts(omm)
    metadata["MEAN_ELEMENT_THEORY"] = "SGP4-XP"
    data.pop("BSTAR")
    data.pop("MEAN_MOTION_DDOT")
    data["BTERM"] = "0.01"
    data["AGOM"] = "0.001"
    xp_omm = OrbitMeanElementsMessage(header, metadata, data)

    with pytest.raises(ValueError, match="requires an SGP4 mean element theory"):
        xp_omm.to_oem(xp_omm.epoch, xp_omm.epoch + 600 * u.s, 600)


@pytest.mark.parametrize("frame", ("TEME", "ICRF"))
def test_to_oem_matches_at(omm, frame):
    start_epoch = omm.epoch + 600 * u.s
    stop_epoch = start_epoch + 650 * u.s
    oem = omm.to_oem(start_epoch, stop_epoch, 600, frame=frame)

    state = omm.at(start_epoch, frame=frame)
    oem_state = oem.states[0]

    assert oem_state.epoch == state.epoch
    assert oem_state.frame == state.frame
    np.testing.assert_allclose(oem_state.position, state.position)
    np.testing.assert_allclose(oem_state.velocity, state.velocity)
    compare = state - oem_state
    assert compare.range == 0
    assert compare.range_rate == 0
    final_state = oem.states[-1]
    assert final_state.epoch == stop_epoch
    assert format_epoch(final_state.epoch) == format_epoch(
        oem.segments[0].metadata["STOP_TIME"]
    )


def test_to_oem_preserves_object_identity(omm):
    oem = omm.to_oem(omm.epoch, omm.epoch + 600 * u.s, 600)

    assert oem.segments[0].metadata["OBJECT_NAME"] == "ISS (ZARYA)"
    assert oem.segments[0].metadata["OBJECT_ID"] == "1998-067A"


def test_to_oem_contains_fractional_boundary_states(omm):
    start = Time("2019-12-09T20:42:09.123789", scale="utc")
    stop = Time("2019-12-09T20:53:00.987123", scale="utc")
    message = omm.to_oem(start, stop, 600, frame="TEME")

    assert message.states[0].epoch == start
    assert message.states[-1].epoch == stop
    for epoch in (start, stop):
        assert epoch in message
        np.testing.assert_allclose(
            message(epoch).position, omm.at(epoch, frame="TEME").position
        )
    assert start.precision == stop.precision == 3


@pytest.mark.parametrize(
    "section, changes, message",
    (
        ("header", {"CCSDS_OMM_VERS": "1.0"}, "Unsupported OMM version"),
        (
            "data",
            {"SEMI_MAJOR_AXIS": "6800"},
            "Exactly one of SEMI_MAJOR_AXIS or MEAN_MOTION",
        ),
        (
            "data",
            {"MEAN_MOTION": None},
            "Exactly one of SEMI_MAJOR_AXIS or MEAN_MOTION",
        ),
    ),
)
def test_validation(omm, section, changes, message):
    header, metadata, data = _parts(omm)
    target = {"header": header, "metadata": metadata, "data": data}[section]
    for key, value in changes.items():
        if value is None:
            target.pop(key)
        else:
            target[key] = value
    with pytest.raises(ValueError, match=message):
        OrbitMeanElementsMessage(header, metadata, data)


@pytest.mark.parametrize("field", ("CREATION_DATE", "ORIGINATOR"))
def test_required_header_fields_must_be_present(omm, field):
    header, metadata, data = _parts(omm)
    header.pop(field)
    with pytest.raises(KeyError, match=field):
        OrbitMeanElementsMessage(header, metadata, data)


@pytest.mark.parametrize(
    "section, changes, message",
    (
        ("header", {"CCSDS_OMM_VERS": "1.0"}, "Unsupported OMM version"),
        ("header", {"CLASSIFICATION": "CUI"}, "CLASSIFICATION.*v2.0"),
        ("header", {"MESSAGE_ID": "ISS-TEST"}, "MESSAGE_ID.*v2.0"),
        ("data", {"BTERM": "0.01"}, "BTERM.*v2.0"),
        ("data", {"AGOM": "0.001"}, "AGOM.*v2.0"),
        ("metadata", {"MEAN_ELEMENT_THEORY": "SGP4-XP"}, "SGP4-XP.*v2.0"),
        (
            "data",
            {"SEMI_MAJOR_AXIS": "6800"},
            "Exactly one of SEMI_MAJOR_AXIS or MEAN_MOTION",
        ),
    ),
)
def test_v2_validation(omm_v2, section, changes, message):
    header, metadata, data = _parts(omm_v2)
    target = {"header": header, "metadata": metadata, "data": data}[section]
    target.update(changes)
    with pytest.raises(ValueError, match=message):
        OrbitMeanElementsMessage(header, metadata, data)


@pytest.mark.parametrize("field", ("MEAN_MOTION_DOT", "MEAN_MOTION_DDOT"))
def test_v2_sgp_requires_mean_motion_derivatives(omm_v2, field):
    header, metadata, data = _parts(omm_v2)
    metadata["MEAN_ELEMENT_THEORY"] = "SGP"
    data.pop(field)
    with pytest.raises(ValueError, match=f"{field} is required for SGP"):
        OrbitMeanElementsMessage(header, metadata, data)


def test_at_requires_scalar_time(omm):
    with pytest.raises(TypeError, match="scalar"):
        omm.at(Time(["2019-12-09T16:38:29"], scale="utc"))
