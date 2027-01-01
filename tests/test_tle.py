import pytest
from astropy import units
from astropy.coordinates import GCRS, SkyCoord
from astropy.time import Time, TimeDelta
from sgp4.api import Satrec

from oem import OrbitEphemerisMessage
from oem.tle import satrec_to_oem, tle_to_oem
from oem.tools import format_epoch

SAMPLE_TLE = (
    "1 25544U 98067A   19343.69339541  .00001764  00000-0  38792-4 0  9991",
    "2 25544  51.6439 211.2001 0007417  17.6667  85.6398 15.50103472202482",
)


@pytest.mark.parametrize("frame", ("TEME", "ICRF"))
def test_sample(frame):
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc")
    stop_epoch = start_epoch + TimeDelta(1 * units.day)
    oem = tle_to_oem(SAMPLE_TLE, start_epoch, stop_epoch, 3600, frame=frame)
    assert len(oem._segments) == 1
    assert oem.segments[0].metadata["REF_FRAME"] == frame


@pytest.mark.parametrize("frame", ("TEME", "ICRF"))
def test_tle_states_match_independent_frame_conversion(frame):
    start = Time("2019-12-09T20:42:09", scale="utc")
    stop = start + TimeDelta(600, format="sec")
    satrec = Satrec.twoline2rv(*SAMPLE_TLE)
    oem = tle_to_oem(SAMPLE_TLE, start, stop, 600, frame=frame)

    for state in oem.states:
        # Obtain TEME coordinates directly from SGP4, not from the OEM sampler.
        error, position, velocity = satrec.sgp4(state.epoch.jd1, state.epoch.jd2)
        assert error == 0
        expected = SkyCoord(
            x=position[0] * units.km,
            y=position[1] * units.km,
            z=position[2] * units.km,
            v_x=velocity[0] * units.km / units.s,
            v_y=velocity[1] * units.km / units.s,
            v_z=velocity[2] * units.km / units.s,
            frame="teme",
            obstime=state.epoch,
            representation_type="cartesian",
            differential_type="cartesian",
        )
        if frame == "ICRF":
            expected = expected.transform_to(GCRS(obstime=state.epoch))

        assert state.frame == frame
        assert state.position == pytest.approx(
            expected.cartesian.xyz.to_value(units.km), rel=0, abs=1e-8
        )
        assert state.velocity == pytest.approx(
            expected.velocity.d_xyz.to_value(units.km / units.s), rel=0, abs=1e-10
        )


def test_generated_oem_data_reaches_metadata_stop():
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc", precision=6)
    stop_epoch = start_epoch + TimeDelta(650, format="sec")

    oem = tle_to_oem(SAMPLE_TLE, start_epoch, stop_epoch, 600, frame="TEME")
    segment = oem.segments[0]

    final_state = list(segment.states)[-1]
    assert final_state.epoch == stop_epoch
    assert format_epoch(final_state.epoch) == format_epoch(
        segment.metadata["STOP_TIME"]
    )


@pytest.mark.parametrize("precision", (0, 3, 6, 9))
@pytest.mark.parametrize("scale", ("utc", "tt"))
@pytest.mark.parametrize("source", ("tle", "satrec"))
@pytest.mark.parametrize("fraction", ("123789", "123789123"))
def test_generated_bounds_ignore_display_precision(precision, scale, source, fraction):
    start = Time(f"2019-12-09T20:42:09.{fraction}", scale="utc")
    stop = Time(f"2019-12-09T20:53:00.{fraction}", scale="utc")
    start, stop = getattr(start, scale), getattr(stop, scale)
    start.precision = stop.precision = precision
    if source == "tle":
        message = tle_to_oem(SAMPLE_TLE, start, stop, 600, frame="TEME")
    else:
        message = satrec_to_oem(
            Satrec.twoline2rv(*SAMPLE_TLE), start, stop, 600, frame="TEME"
        )

    segment = message.segments[0]
    for epoch, state, key in (
        (start, message.states[0], "START_TIME"),
        (stop, message.states[-1], "STOP_TIME"),
    ):
        assert abs((segment.metadata[key] - epoch).sec) < 1.001e-6
        assert state.epoch == epoch
        assert epoch in message
        assert state.epoch in segment
        assert message(epoch).position == pytest.approx(state.position)
        assert segment(state.epoch).velocity == pytest.approx(state.velocity)
    assert start.precision == stop.precision == precision


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_generated_fractional_bounds_round_trip(tmp_path, file_format):
    start = Time("2019-12-09T20:42:09.123789", scale="utc")
    stop = Time("2019-12-09T20:53:00.987123", scale="utc")
    message = tle_to_oem(SAMPLE_TLE, start, stop, 600, frame="TEME")
    path = tmp_path / f"fractional.{file_format}"
    message.save_as(path, file_format=file_format)

    restored = OrbitEphemerisMessage.open(path)
    for epoch in (start, stop):
        assert epoch in restored
        assert restored(epoch).position == pytest.approx(message(epoch).position)
    assert restored.states[0].epoch in restored
    assert restored.states[-1].epoch in restored


def test_equivalent_time_scales_produce_same_states():
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc")
    stop_epoch = start_epoch + TimeDelta(1 * units.hour)

    utc_oem = tle_to_oem(SAMPLE_TLE, start_epoch, stop_epoch, 600, frame="TEME")
    tt_oem = tle_to_oem(SAMPLE_TLE, start_epoch.tt, stop_epoch.tt, 600, frame="TEME")

    for utc_state, tt_state in zip(utc_oem.states, tt_oem.states):
        assert utc_state.epoch == tt_state.epoch
        assert utc_state.position == pytest.approx(tt_state.position)
        assert utc_state.velocity == pytest.approx(tt_state.velocity)


@pytest.mark.parametrize("jd_shift", (0, 0.25, 0.5, 0.75, 1, -0.5, -1, 2, -2))
@pytest.mark.parametrize(
    "tle_epoch, calendar_date",
    (("19343", "2019-12-09"), ("16366", "2016-12-31")),
)
def test_satrec_to_oem_equivalent_epoch_splits(jd_shift, tle_epoch, calendar_date):
    tle = (SAMPLE_TLE[0].replace("19343", tle_epoch), SAMPLE_TLE[1])
    canonical = Satrec.twoline2rv(*tle)
    resplit = Satrec.twoline2rv(*tle)
    # Include non-midnight first parts and fractions outside [0, 1), with
    # rollover in both directions, without changing the stored element epoch.
    resplit.jdsatepoch += jd_shift
    resplit.jdsatepochF -= jd_shift
    assert resplit.jdsatepoch + resplit.jdsatepochF == (
        canonical.jdsatepoch + canonical.jdsatepochF
    )

    start = Time(f"{calendar_date}T16:38:29.363424", scale="utc")
    stop = start + 1 * units.s
    expected = satrec_to_oem(canonical, start, stop, 1, frame="TEME")
    actual = satrec_to_oem(resplit, start, stop, 1, frame="TEME")
    assert len(actual.states) == len(expected.states) == 2
    for seconds, (reference, state) in enumerate(zip(expected.states, actual.states)):
        # The calendar timestamp is the exact TLE epoch, even on a leap-second
        # day: treating the uniform SGP4 JD as a UTC quasi-JD would shift it.
        error, position, velocity = canonical.sgp4_tsince(seconds / 60)
        assert error == 0
        assert reference.position == pytest.approx(position, rel=0, abs=1e-8)
        assert reference.velocity == pytest.approx(velocity, rel=0, abs=1e-11)
        assert state.epoch == reference.epoch
        assert state.position == pytest.approx(reference.position, rel=0, abs=1e-8)
        assert state.velocity == pytest.approx(reference.velocity, rel=0, abs=1e-11)


def test_non_utc_epochs_generate_consistent_utc_oem():
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc").tt
    stop_epoch = start_epoch + TimeDelta(60 * units.s)

    oem = tle_to_oem(SAMPLE_TLE, start_epoch, stop_epoch, 60, frame="TEME")
    segment = oem.segments[0]
    state = oem.states[0]

    assert segment.metadata["TIME_SYSTEM"] == "UTC"
    assert segment.metadata["START_TIME"].scale == "utc"
    assert segment.metadata["START_TIME"] == start_epoch.utc
    assert segment.metadata["STOP_TIME"] == stop_epoch.utc
    assert state.epoch.scale == "utc"
    assert state.epoch in segment


@pytest.mark.parametrize("frame", ("TEME", "ICRF"))
def test_convert_and_compare(frame):
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc")
    stop_epoch = start_epoch + TimeDelta(1 * units.day)
    origin = tle_to_oem(SAMPLE_TLE, start_epoch, stop_epoch, 600, frame=frame)
    target = tle_to_oem(SAMPLE_TLE, *origin.span, 600, frame=frame)
    compare = target - origin
    assert not compare.is_empty
    for compare in compare.steps(3600):
        assert compare.range == 0 and compare.range_rate == 0


def test_bad_frame():
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc")
    stop_epoch = start_epoch + TimeDelta(1 * units.day)
    with pytest.raises(ValueError):
        tle_to_oem(SAMPLE_TLE, start_epoch, stop_epoch, 3600, frame="aBcDe")


def test_bad_tle():
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc")
    stop_epoch = start_epoch + TimeDelta(1 * units.day)
    with pytest.raises(ValueError):
        tle_to_oem(["", ""], start_epoch, stop_epoch, 3600)


def test_tle_conversion_uses_catalog_number_identity():
    start_epoch = Time("2019-12-09T20:42:09.000", scale="utc")
    oem = tle_to_oem(
        SAMPLE_TLE, start_epoch, start_epoch + TimeDelta(1 * units.day), 3600
    )

    assert oem.segments[0].metadata["OBJECT_NAME"] == "25544"
    assert oem.segments[0].metadata["OBJECT_ID"] == "25544"
