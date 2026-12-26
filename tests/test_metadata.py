import pytest
from astropy.time import Time

from oem.components import MetaDataSection

USEABLE_TIMES = {
    "USEABLE_START_TIME": "2026-01-01T00:00:10",
    "USEABLE_STOP_TIME": "2026-01-01T00:00:50",
}


@pytest.fixture
def fields():
    return {
        "OBJECT_NAME": "TEST",
        "OBJECT_ID": "2026-001A",
        "CENTER_NAME": "EARTH",
        "REF_FRAME": "EME2000",
        "TIME_SYSTEM": "UTC",
        "START_TIME": "2026-01-01T00:00:00",
        "STOP_TIME": "2026-01-01T00:01:00",
    }


@pytest.mark.parametrize("version", ("1.0", "2.0", "3.0"))
@pytest.mark.parametrize(
    "initial, key, value, error",
    (
        ({}, "START_TIME", "2026-01-01T00:02:00", "START_TIME"),
        ({}, "STOP_TIME", "2025-12-31T23:59:59", "START_TIME"),
        (USEABLE_TIMES, "START_TIME", "2026-01-01T00:00:20", "before START_TIME"),
        (USEABLE_TIMES, "STOP_TIME", "2026-01-01T00:00:40", "after STOP_TIME"),
        ({}, "USEABLE_START_TIME", "2025-12-31T23:59:59", "before START_TIME"),
        ({}, "USEABLE_STOP_TIME", "2026-01-01T00:02:00", "after STOP_TIME"),
        (
            USEABLE_TIMES,
            "USEABLE_START_TIME",
            "2026-01-01T00:00:55",
            "after USEABLE_STOP_TIME",
        ),
        (
            USEABLE_TIMES,
            "USEABLE_STOP_TIME",
            "2026-01-01T00:00:05",
            "after USEABLE_STOP_TIME",
        ),
        ({}, "INTERPOLATION", "LAGRANGE", "Missing required header"),
        (
            {"INTERPOLATION": "LAGRANGE", "INTERPOLATION_DEGREE": "3"},
            "INTERPOLATION_DEGREE",
            "2.5",
            "Invalid integer",
        ),
        ({}, "START_TIME", "not an epoch", None),
        ({}, "UNSUPPORTED", "value", "Invalid key"),
    ),
)
def test_invalid_assignment_preserves_metadata(
    fields, version, initial, key, value, error
):
    fields.update(initial)
    metadata = MetaDataSection(fields, version=version)
    original = metadata.copy()
    raw_fields = fields.copy()
    serialized = metadata._to_string()

    with pytest.raises(ValueError, match=error):
        metadata[key] = value

    assert metadata == original
    assert metadata._fields == raw_fields
    assert fields == raw_fields
    assert metadata._to_string() == serialized
    assert metadata.copy() == original


def test_invalid_version_assignment_does_not_add_field(fields):
    metadata = MetaDataSection(fields, version="1.0")
    original = metadata.copy()

    with pytest.raises(ValueError, match="not supported in OEM v1.0"):
        metadata["REF_FRAME_EPOCH"] = "2000-01-01T12:00:00"

    assert "REF_FRAME_EPOCH" not in metadata
    assert metadata == original
    assert fields == original._fields


@pytest.mark.parametrize("version", ("1.0", "2.0", "3.0"))
@pytest.mark.parametrize(
    "initial, key, value",
    (
        ({}, "OBJECT_NAME", "RENAMED"),
        ({}, "CENTER_NAME", "MARS"),
        ({}, "REF_FRAME", "ICRF"),
        ({}, "TIME_SYSTEM", "TAI"),
        ({}, "START_TIME", "2026-01-01T00:00:05"),
        ({}, "STOP_TIME", "2026-01-01T00:00:55"),
        ({}, "START_TIME", "2026-01-01T00:01:00"),
        ({}, "STOP_TIME", "2026-01-01T00:00:00"),
        ({}, "USEABLE_START_TIME", "2026-01-01T00:00:10"),
        ({}, "USEABLE_STOP_TIME", "2026-01-01T00:00:50"),
        (USEABLE_TIMES, "USEABLE_START_TIME", "2026-01-01T00:00:20"),
        (USEABLE_TIMES, "USEABLE_STOP_TIME", "2026-01-01T00:00:40"),
        (USEABLE_TIMES, "START_TIME", "2026-01-01T00:00:10"),
        (USEABLE_TIMES, "STOP_TIME", "2026-01-01T00:00:50"),
        ({"INTERPOLATION_DEGREE": "3"}, "INTERPOLATION", "LAGRANGE"),
        (
            {"INTERPOLATION": "LAGRANGE", "INTERPOLATION_DEGREE": "3"},
            "INTERPOLATION_DEGREE",
            "1",
        ),
    ),
)
def test_valid_assignment_matches_construction(fields, version, initial, key, value):
    fields.update(initial)
    expected = MetaDataSection({**fields, key: value}, version=version)
    metadata = MetaDataSection(fields, version=version)

    metadata[key] = value

    assert metadata == expected
    assert metadata._to_string() == expected._to_string()
    assert metadata.copy() == expected
    assert metadata.version == version


@pytest.mark.parametrize("version", ("2.0", "3.0"))
def test_supported_frame_epoch_assignment(fields, version):
    metadata = MetaDataSection(fields, version=version)

    metadata["REF_FRAME_EPOCH"] = "2000-01-01T12:00:00"

    assert metadata["REF_FRAME_EPOCH"] == Time("2000-01-01T12:00:00", scale="utc")
    assert metadata.copy() == metadata


def test_valid_assignment_after_failed_assignment(fields):
    metadata = MetaDataSection(fields)

    with pytest.raises(ValueError):
        metadata["STOP_TIME"] = "2025-12-31T23:59:59"
    metadata["STOP_TIME"] = "2026-01-01T00:00:30"

    assert metadata["STOP_TIME"] == Time("2026-01-01T00:00:30", scale="utc")
    assert metadata.copy() == metadata
