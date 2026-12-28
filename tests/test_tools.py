import pytest
from astropy.time import Time, TimeDelta

from oem import tools
from oem.components.header import HeaderSection
from oem.components.metadata import MetaDataSection


@pytest.mark.parametrize(
    ("contents", "expected"),
    (
        ("<oem />", False),
        ("\n\t<!-- leading comment -->\n<omm />", False),
        ("CCSDS_OEM_VERS = 2.0\n", True),
    ),
)
def test_is_kvn_detects_first_non_whitespace_character(tmp_path, contents, expected):
    message_path = tmp_path / "message"
    message_path.write_text(contents)
    assert tools.is_kvn(message_path) is expected


def test_parse_integer():
    tools.parse_integer(1, None)
    tools.parse_integer(1.0, None)
    with pytest.raises(ValueError):
        tools.parse_integer(1.1, None)


def test_format_epoch():
    assert (
        tools.format_epoch(Time("2024-02-08T19:46:03.597928", precision=6))
        == "2024-02-08T19:46:03.597928"
    )


@pytest.mark.parametrize("scale", ("utc", "tt", "tdb"))
@pytest.mark.parametrize(
    "timestamp",
    (
        "2025-01-01T00:00:00.123789",
        "2025-01-01T00:00:00.123789123",
        "2025-01-01T00:00:00.123789987",
        "2025-01-01T23:59:59.999999987",
    ),
)
def test_format_epoch_bounds_contains_full_precision_epoch(scale, timestamp):
    epoch = Time(timestamp, scale=scale)
    start, stop = (
        Time(text, scale=scale) for text in tools._format_epoch_bounds(epoch, epoch)
    )

    assert start <= epoch <= stop
    assert (epoch - start).sec < 1.001e-6
    assert (stop - epoch).sec < 1.001e-6
    assert epoch.precision == 3


@pytest.mark.parametrize(
    "timestamp",
    ("2016-12-31T23:59:59.999999987", "2016-12-31T23:59:60.999999987"),
)
def test_format_epoch_bounds_across_leap_second(timestamp):
    epoch = Time(timestamp, scale="utc")
    start, stop = (
        Time(text, scale="utc") for text in tools._format_epoch_bounds(epoch, epoch)
    )

    assert start <= epoch <= stop
    assert (stop - start).sec == pytest.approx(1e-6, abs=1e-10)


@pytest.mark.parametrize("index, direction", [(0, -1), (1, 1)])
@pytest.mark.parametrize("scale", ["utc", "tai"])
def test_epoch_span_contains_allows_only_boundary_roundoff(index, direction, scale):
    span = (Time("2024-01-01"), Time("2024-01-02"))
    boundary = getattr(span[index], scale)

    assert tools.epoch_span_contains(
        span, boundary + TimeDelta(direction * 1e-11, format="sec")
    )
    for seconds in (1e-9, 2):
        assert not tools.epoch_span_contains(
            span, boundary + TimeDelta(direction * seconds, format="sec")
        )


@pytest.mark.parametrize("precision", (3, 6, 9))
def test_format_epoch_always_uses_six_fractional_digits(precision):
    epoch = Time("2000-01-01T12:00:00.1234567", scale="tt", precision=precision)

    assert tools.format_epoch(epoch) == "2000-01-01T12:00:00.123457"
    assert epoch.precision == precision


@pytest.mark.parametrize("precision", (3, 6, 9))
def test_format_epoch_array_always_uses_six_fractional_digits(precision):
    epochs = Time(
        ("2000-01-01T12:00:00.1234567", "2024-02-08T19:46:03.9999999"),
        scale="tt",
        precision=precision,
    )

    assert list(tools.format_epoch(epochs)) == [
        "2000-01-01T12:00:00.123457",
        "2024-02-08T19:46:04.000000",
    ]
    assert epochs.precision == precision


def test_metadata_epoch_retains_nanosecond_precision():
    metadata = {
        "OBJECT_NAME": "OBJECT",
        "OBJECT_ID": "1998-067A",
        "CENTER_NAME": "EARTH",
        "REF_FRAME": "ICRF",
        "TIME_SYSTEM": "UTC",
        "START_TIME": "2024-02-08T19:46:03.123456789",
        "STOP_TIME": "2024-02-08T19:46:04.123456789",
    }
    state_epoch = tools._bulk_parse_epochs((metadata["START_TIME"],), metadata)[0]

    parsed = MetaDataSection(metadata)["START_TIME"]

    assert parsed == state_epoch
    assert parsed == Time(metadata["START_TIME"], format="isot", scale="utc")
    assert tools.format_epoch(parsed) == "2024-02-08T19:46:03.123457"


def test_metadata_epoch_accepts_yday_with_trailing_z():
    metadata = {"TIME_SYSTEM": "UTC"}
    epoch = "2024-039T19:46:03.123456789Z"

    parsed = tools.parse_epoch(epoch, metadata)
    state_epoch = tools._bulk_parse_epochs((epoch,), metadata)[0]

    assert parsed == state_epoch
    assert parsed == Time("2024:039:19:46:03.123456789", format="yday", scale="utc")


def test_metadata_epoch_preserves_existing_calendar_syntax():
    parsed = tools.parse_epoch(" 2024-02-08T19:46:03Z ", {"TIME_SYSTEM": "UTC"})

    assert parsed == Time("2024-02-08T19:46:03", format="isot", scale="utc")


def test_creation_date_accepts_utc_leap_second():
    header = HeaderSection(
        {
            "CCSDS_OEM_VERS": "2.0",
            "CREATION_DATE": "2016-12-31T23:59:60Z",
            "ORIGINATOR": "ORIGINATOR",
        }
    )

    assert header["CREATION_DATE"].isot == "2016-12-31T23:59:60.000000"


def test_metadata_epoch_accepts_utc_leap_second():
    parsed = tools.parse_epoch("2016-12-31T23:59:60Z", {"TIME_SYSTEM": "UTC"})

    assert parsed.isot == "2016-12-31T23:59:60.000000"


def test_metadata_epoch_rejects_z_for_non_utc_time_system():
    with pytest.raises(ValueError):
        tools.parse_epoch("2024-02-08T19:46:03Z", {"TIME_SYSTEM": "TAI"})


def test_parse_epoch_unsupported_time_system_warns():
    metadata = {"TIME_SYSTEM": "ABCD"}

    with pytest.warns(UserWarning, match="Unsupported TIME_SYSTEM 'abcd'"):
        parsed_epoch = tools.parse_epoch("2024-02-08T19:46:03.597928", metadata)

    assert isinstance(parsed_epoch, Time)
    assert parsed_epoch.scale == "local"


def test_bulk_parse_epochs_unsupported_time_system_warns():
    metadata = {"TIME_SYSTEM": "ABCD"}
    epochs = ("2024-02-08T19:46:03.597928", "2024-02-08T19:46:04.597928")

    with pytest.warns(UserWarning, match="Unsupported TIME_SYSTEM 'abcd'"):
        parsed_epochs = tools._bulk_parse_epochs(epochs, metadata)

    assert isinstance(parsed_epochs, Time)
    assert parsed_epochs.scale == "local"
    assert len(parsed_epochs) == len(epochs)


@pytest.mark.parametrize("representation", ("array", "tuple", "list"))
@pytest.mark.parametrize(
    "offsets, valid",
    (
        ((), True),
        ((0,), True),
        ((0, 1), True),
        ((0, 1e-9), True),
        ((0, 0), False),
        ((1, 0), False),
        ((0, 2, 1), False),
    ),
)
def test_require_increasing_epochs(representation, offsets, valid):
    epochs = Time("2025-01-01", scale="utc") + TimeDelta(offsets, format="sec")
    original = epochs.copy()
    if representation != "array":
        epochs = {"tuple": tuple, "list": list}[representation](epochs)

    if valid:
        tools._require_increasing_epochs(epochs)
    else:
        with pytest.raises(ValueError, match="not ordered by epoch"):
            tools._require_increasing_epochs(epochs)

    assert list(epochs) == list(original)


@pytest.mark.parametrize("offset", (0, 1))
def test_require_increasing_epochs_with_mixed_time_scales(offset):
    first = Time("2025-01-01", scale="utc")
    second = (first + TimeDelta(offset, format="sec")).tai
    if offset:
        tools._require_increasing_epochs((first, second))
    else:
        with pytest.raises(ValueError, match="not ordered by epoch"):
            tools._require_increasing_epochs((first, second))
    assert first.scale == "utc"
    assert second.scale == "tai"


def test_require_increasing_epochs_across_leap_second():
    epochs = Time(
        ("2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"),
        scale="utc",
    )

    tools._require_increasing_epochs(epochs)
    with pytest.raises(ValueError, match="not ordered by epoch"):
        tools._require_increasing_epochs(epochs[::-1])


@pytest.mark.parametrize(
    "duration, step, expected_elapsed",
    (
        (10, 2, (0, 2, 4, 6, 8, 10)),
        (0.3, 0.1, (0, 0.1, 0.2, 0.3)),
    ),
)
def test_time_range_includes_exact_step_stop(duration, step, expected_elapsed):
    start = Time("2024-02-08T19:46:03", scale="utc")
    stop = start + TimeDelta(duration, format="sec")

    epochs = list(tools.time_range(start, stop, step))

    assert epochs == [
        start + TimeDelta(elapsed, format="sec") for elapsed in expected_elapsed[:-1]
    ] + [stop]


def test_time_range_appends_non_divisible_stop():
    start = Time("2024-02-08T19:46:03", scale="utc")
    stop = start + TimeDelta(10, format="sec")

    epochs = list(tools.time_range(start, stop, 4))

    assert epochs == [
        start,
        start + TimeDelta(4, format="sec"),
        start + TimeDelta(8, format="sec"),
        stop,
    ]


def test_time_range_zero_duration_yields_one_epoch():
    epoch = Time("2024-02-08T19:46:03", scale="utc")

    assert list(tools.time_range(epoch, epoch, 10)) == [epoch]


@pytest.mark.parametrize("scale", ("utc", "tai", "tt"))
@pytest.mark.parametrize("precision", (3, 6, 9))
@pytest.mark.parametrize(
    "start_text, stop_text, step, count",
    (
        ("2024-01-01T00:10:00", "2024-01-01T00:12:00", 30, 5),
        ("2019-12-09T16:39:00", "2019-12-09T18:39:00", 120, 61),
        ("2024-01-01T00:10:00", "2024-01-01T00:10:00.3", 0.1, 4),
    ),
)
def test_time_range_does_not_repeat_stop(
    scale, precision, start_text, stop_text, step, count
):
    start = Time(start_text, scale=scale, precision=precision)
    stop = Time(stop_text, scale=scale, precision=precision)

    epochs = list(tools.time_range(start, stop, step))
    formatted = [tools.format_epoch(epoch) for epoch in epochs]

    assert len(epochs) == count
    assert epochs[0] is start
    assert epochs[-1] is stop
    assert all(left < right for left, right in zip(epochs, epochs[1:]))
    assert len(set(formatted)) == count


@pytest.mark.parametrize("offset, count", ((-1e-9, 4), (1e-9, 5)))
def test_time_range_preserves_distinct_nanosecond_stop(offset, count):
    start = Time("2024-01-01T00:10:00", scale="utc")
    cadence_stop = start + TimeDelta(3, format="sec")
    stop = cadence_stop + TimeDelta(offset, format="sec")

    epochs = list(tools.time_range(start, stop, 1))

    assert len(epochs) == count
    assert epochs[-1] is stop
    if offset > 0:
        assert epochs[-2] == cadence_stop


def test_time_range_includes_leap_second_and_stop_once():
    start = Time("2016-12-31T23:59:59", scale="utc")
    stop = Time("2017-01-01T00:00:00", scale="utc")

    epochs = list(tools.time_range(start, stop, 1))

    assert len(epochs) == 3
    assert epochs[0] is start
    assert epochs[1].isot == "2016-12-31T23:59:60.000"
    assert epochs[-1] is stop


@pytest.mark.parametrize("step", (0, -1))
def test_time_range_rejects_nonpositive_step(step):
    start = Time("2024-01-01T00:10:00", scale="utc")
    stop = Time("2024-01-01T00:12:00", scale="utc")

    with pytest.raises(ValueError, match="step_sec must be positive"):
        list(tools.time_range(start, stop, step))


def test_time_range_reversed_span_is_empty():
    start = Time("2024-01-01T00:12:00", scale="utc")
    stop = Time("2024-01-01T00:10:00", scale="utc")

    assert list(tools.time_range(start, stop, 30)) == []


@pytest.mark.parametrize("reverse", (False, True))
@pytest.mark.parametrize("scale", ("utc", "tai"))
@pytest.mark.parametrize(
    "first_bounds, second_bounds, expected_bounds",
    (
        ((0, 1), (1, 2), (1, 1)),
        ((1, 1), (1, 1), (1, 1)),
        ((0, 2), (1, 1), (1, 1)),
        ((0, 2), (1, 3), (1, 2)),
        ((0, 1), (2, 3), None),
    ),
)
def test_epoch_span_overlap_is_inclusive(
    first_bounds, second_bounds, expected_bounds, scale, reverse
):
    epochs = Time([f"2025-01-01T00:00:0{seconds}" for seconds in range(4)], scale="utc")
    first = tuple(epochs[index] for index in first_bounds)
    second = tuple(getattr(epochs[index], scale) for index in second_bounds)
    if reverse:
        first, second = second, first

    overlap = tools.epoch_span_overlap(first, second)

    if expected_bounds is None:
        assert overlap is None
    else:
        assert overlap == tuple(epochs[index] for index in expected_bounds)
