import json
from urllib.parse import parse_qs, urlsplit

import pytest
from astropy.time import Time

from oem import OrbitEphemerisMessage
from oem.horizons import horizons_to_oem

RESULT = """
Target body name: Mars (499)                      {source: mar099}
Center body name: Earth (399)                     {source: DE441}
Center-site name: BODY CENTER
$$SOE
2460676.500000000, A.D. 2025-Jan-01 00:00:00.0000, -5.131243251395218E+07,  7.395563972951464E+07,  3.936954332707308E+07,  7.779268790844085E+00, -3.973484497151238E-01,  2.839990146499576E-01,
2460676.541666667, A.D. 2025-Jan-01 01:00:00.0000, -5.128442968203197E+07,  7.395423264390281E+07,  3.937057542487966E+07,  7.777857596610779E+00, -3.843660900671573E-01,  2.893885105354175E-01,
$$EOE
"""

SITE_RESULT = """
Target body name: Earth (399)                     {source: DE441}
Center body name: Earth (399)                     {source: DE441}
Center-site name: Mauna Kea
Center cylindric: 204.5278, 6006.35451, 2151.0229 {E-lon(deg),Dxy(km),Dz(km)}
$$SOE
2460676.500000000, A.D. 2025-Jan-01 00:00:00.0000, -3.459518124600110E+03,  4.913590062524923E+03, -2.142792817133121E+03, -3.583089731202376E-01, -2.518916691104831E-01,  8.792191793651878E-04,
2460676.541666667, A.D. 2025-Jan-01 01:00:00.0000, -4.616321926152586E+03,  3.848817853130823E+03, -2.139945565121212E+03, -2.806647808406881E-01, -3.362473864680433E-01,  6.934931481824522E-04,
$$EOE
"""
SITE_CENTER = (
    "Earth: Mauna Kea (cylindrical: 204.5278 deg, 6006.35451 km, 2151.0229 km)"
)


class Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


@pytest.mark.parametrize(
    "center, requested_center",
    [
        ("399", "500@399"),
        ("500@399", "500@399"),
        ("@399", "@399"),
        ("g@399", "g@399"),
        ("geo@399", "geo@399"),
        (" 500 @ 399 ", " 500 @ 399 "),
        (" GEO @399", " GEO @399"),
    ],
)
def test_horizons_to_oem(monkeypatch, center, requested_center):
    requested = {}

    def urlopen(url, timeout):
        requested.update(parse_qs(urlsplit(url).query))
        assert timeout == 10
        return Response({"result": RESULT})

    monkeypatch.setattr("oem.horizons.urlopen", urlopen)
    oem = horizons_to_oem(
        "499",
        center,
        Time("2025-01-01T00:00:00", scale="utc"),
        Time("2025-01-01T01:00:00", scale="utc"),
        step_size="1h",
        timeout=10,
    )

    assert requested["COMMAND"] == ["'499'"]
    assert requested["CENTER"] == [f"'{requested_center}'"]
    assert requested["EPHEM_TYPE"] == ["VECTORS"]
    assert requested["TIME_TYPE"] == ["UT"]
    assert requested["CAL_TYPE"] == ["GREGORIAN"]
    assert requested["OUT_UNITS"] == ["KM-S"]
    assert requested["REF_SYSTEM"] == ["ICRF"]
    assert oem.segments[0].metadata["OBJECT_NAME"] == "Mars"
    assert oem.segments[0].metadata["OBJECT_ID"] == "499"
    assert oem.segments[0].metadata["TIME_SYSTEM"] == "UTC"
    assert len(oem.states) == 2
    assert oem.states[0].position.tolist() == pytest.approx(
        [-51312432.51395218, 73955639.72951464, 39369543.32707308]
    )


def test_horizons_utc_vectors_on_a_leap_second_day(monkeypatch):
    result = """
Target body name: Moon (301)                      {source: DE441}
Center body name: Earth (399)                     {source: DE441}
Center-site name: BODY CENTER
$$SOE
2457754.000000000, A.D. 2016-Dec-31 12:00:00.0000, 226737, -300810, -111858, 0.79, 0.58, 0.16,
2457754.041666667, A.D. 2016-Dec-31 13:00:00.0000, 229596, -298683, -111249, 0.79, 0.59, 0.17,
$$EOE
"""
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response({"result": result}),
    )
    start = Time("2016-12-31T12:00:00", scale="utc")
    stop = Time("2016-12-31T13:00:00", scale="utc")

    oem = horizons_to_oem("301", "399", start, stop)

    assert [
        (state.epoch - epoch).sec for state, epoch in zip(oem.states, (start, stop))
    ] == (pytest.approx([0, 0], abs=1e-9))
    assert start in oem
    assert oem.states[0].position.tolist() == [226737, -300810, -111858]


@pytest.mark.parametrize(
    "time_system, scale", (("UT", "utc"), ("TT", "tt"), ("TDB", "tdb"))
)
@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_horizons_fractional_bounds(
    monkeypatch, tmp_path, time_system, scale, file_format
):
    result = RESULT.replace("00:00:00.0000", "00:00:00.123789987").replace(
        "01:00:00.0000", "01:00:00.987123123"
    )
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response({"result": result}),
    )
    message = horizons_to_oem(
        "499",
        "399",
        Time("2025-01-01", scale=scale),
        Time("2025-01-02", scale=scale),
        time_system=time_system,
    )

    for state, key in (
        (message.states[0], "START_TIME"),
        (message.states[-1], "STOP_TIME"),
    ):
        assert abs((message.segments[0].metadata[key] - state.epoch).sec) < 1.001e-6
        assert state.epoch in message
        assert message(state.epoch).position == pytest.approx(state.position)

    path = tmp_path / f"fractional.{file_format}"
    message.save_as(path, file_format=file_format)
    restored = OrbitEphemerisMessage.open(path)
    assert restored.states[0].epoch in restored
    assert restored.states[-1].epoch in restored
    for state in restored.states:
        assert state.epoch in restored
        assert restored(state.epoch).velocity == pytest.approx(state.velocity)


@pytest.mark.parametrize(
    "center",
    [
        "568@399",
        " 568 @ 399 ",
        "Mauna Kea@399",
        "399",  # The response, not the input syntax, identifies the origin.
    ],
)
def test_horizons_topocentric_origin(monkeypatch, center):
    requested = {}

    def urlopen(url, timeout):
        requested.update(parse_qs(urlsplit(url).query))
        return Response({"result": SITE_RESULT})

    monkeypatch.setattr("oem.horizons.urlopen", urlopen)
    oem = horizons_to_oem(
        "399",
        center,
        Time("2025-01-01", scale="utc"),
        Time("2025-01-01T01:00:00", scale="utc"),
    )

    expected_center = center if "@" in center else f"500@{center}"
    assert requested["CENTER"] == [f"'{expected_center}'"]
    assert requested["REF_PLANE"] == ["FRAME"]
    assert requested["VEC_CORR"] == ["NONE"]
    assert oem.segments[0].metadata["CENTER_NAME"] == SITE_CENTER
    assert oem.states[0].center == SITE_CENTER
    assert oem.states[0].frame == "ICRF"
    assert oem.states[0].position.tolist() == pytest.approx(
        [-3459.518124600110, 4913.590062524923, -2142.792817133121]
    )
    assert oem.states[0].velocity.tolist() == pytest.approx(
        [-0.3583089731202376, -0.2518916691104831, 0.0008792191793651878]
    )


@pytest.mark.parametrize("site", ["BODY CENTER", "GEOCENTRIC", " body center "])
def test_horizons_body_center_site_labels(monkeypatch, site):
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response(
            {"result": RESULT.replace("BODY CENTER", site)}
        ),
    )
    horizons_to_oem("499", "399", Time("2025-01-01"), Time("2025-01-02"))


@pytest.mark.parametrize(
    "center, body, site",
    [
        ("675@", "Earth (399)", "Palomar Mountain"),
        ("Mauna Kea@399", "Earth (399)", "Mauna Kea (25-m, VLBA)"),
        ("1@301", "Moon (301)", "Lunar site"),
        ("Viking-1@499", "Mars (499)", "Viking-1"),
        ("coord@399", "Earth (399)", "(user defined site below)"),
    ],
)
def test_horizons_site_identity_uses_response(monkeypatch, center, body, site):
    result = SITE_RESULT.replace(
        "Center body name: Earth (399)", f"Center body name: {body}"
    ).replace("Mauna Kea", site)
    requested = {}

    def urlopen(url, timeout):
        requested.update(parse_qs(urlsplit(url).query))
        return Response({"result": result})

    monkeypatch.setattr("oem.horizons.urlopen", urlopen)
    oem = horizons_to_oem("399", center, Time("2025-01-01"), Time("2025-01-02"))
    assert requested["CENTER"] == [f"'{center}'"]
    assert oem.segments[0].metadata["CENTER_NAME"] == SITE_CENTER.replace(
        "Earth", body.rsplit(" (", 1)[0]
    ).replace("Mauna Kea", site)


@pytest.mark.parametrize("file_format", ["kvn", "xml"])
@pytest.mark.parametrize("site", ["Mauna Kea", "USER DEFINED"])
def test_horizons_site_round_trip(monkeypatch, tmp_path, file_format, site):
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response(
            {"result": SITE_RESULT.replace("Mauna Kea", site)}
        ),
    )
    oem = horizons_to_oem("399", "568@399", Time("2025-01-01"), Time("2025-01-02"))
    path = tmp_path / f"site.{file_format}"
    oem.save_as(path, file_format=file_format)
    restored = OrbitEphemerisMessage.open(path)
    assert restored.segments[0].metadata["CENTER_NAME"] == SITE_CENTER.replace(
        "Mauna Kea", site
    )
    for original, saved in zip(oem.states, restored.states):
        assert saved.center == original.center
        assert saved.frame == original.frame
        assert saved.position.tolist() == pytest.approx(original.position.tolist())
        assert saved.velocity.tolist() == pytest.approx(original.velocity.tolist())


@pytest.mark.parametrize("site", ["Mauna Kea", "USER DEFINED"])
def test_horizons_different_site_coordinates_are_incompatible(monkeypatch, site):
    result = SITE_RESULT.replace("Mauna Kea", site)

    def create_message(response):
        monkeypatch.setattr(
            "oem.horizons.urlopen",
            lambda *args, **kwargs: Response({"result": response}),
        )
        return horizons_to_oem("399", "568@399", Time("2025-01-01"), Time("2025-01-02"))

    first = create_message(result)
    second = create_message(result.replace("6006.35451", "6007.35451"))
    assert first.states[0].center != second.states[0].center
    with pytest.raises(ValueError, match="central body mismatch"):
        first.states[0] - second.states[0]


@pytest.mark.parametrize(
    "coordinates",
    [
        "204.527800, 6006.354510, 2151.022900",
        "2.045278e2, 6.00635451e3, 2.1510229e3",
    ],
)
def test_horizons_equivalent_site_coordinate_formatting(monkeypatch, coordinates):
    result = SITE_RESULT.replace("204.5278, 6006.35451, 2151.0229", coordinates)
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response({"result": result}),
    )
    oem = horizons_to_oem("399", "568@399", Time("2025-01-01"), Time("2025-01-02"))
    assert oem.states[0].center == SITE_CENTER


def test_horizons_site_is_incompatible_with_body_center(monkeypatch):
    messages = []
    for result in (RESULT, SITE_RESULT):
        monkeypatch.setattr(
            "oem.horizons.urlopen",
            lambda *args, **kwargs: Response({"result": result}),
        )
        messages.append(
            horizons_to_oem("399", "399", Time("2025-01-01"), Time("2025-01-02"))
        )
    with pytest.raises(ValueError, match="central body mismatch"):
        messages[0].segments[0] - messages[1].segments[0]


@pytest.mark.parametrize(
    "old, new",
    [
        ("Center body name: Earth (399)                     {source: DE441}", ""),
        ("Center body name: Earth (399)", "Center body name: "),
        ("Center-site name: Mauna Kea", ""),
        ("Center-site name: Mauna Kea", "Center-site name: "),
        (
            "Center cylindric: 204.5278, 6006.35451, 2151.0229",
            "Center cylindric: ",
        ),
        ("Center cylindric:", "Missing cylindric:"),
        ("204.5278, 6006.35451, 2151.0229", "204.5278, 6006.35451"),
        ("204.5278, 6006.35451, 2151.0229", "204.5278, 6006.35451, 2151.0229, 0"),
        ("6006.35451", "not a number"),
        ("6006.35451", "nan"),
        ("6006.35451", "inf"),
    ],
)
def test_horizons_rejects_unidentified_origins(monkeypatch, old, new):
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response({"result": SITE_RESULT.replace(old, new)}),
    )
    with pytest.raises(ValueError, match="coordinate origin|site coordinates"):
        horizons_to_oem(
            "399",
            "568@399",
            Time("2025-01-01", scale="utc"),
            Time("2025-01-02", scale="utc"),
        )


@pytest.mark.parametrize(
    "center, error",
    [
        ("399", "bad target"),
        ("g: 155.5, 19.8, 4.2@399", "No site matches."),
    ],
)
def test_horizons_api_error(monkeypatch, center, error):
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response({"error": error}),
    )

    with pytest.raises(ValueError, match=f"Horizons API error: {error}"):
        horizons_to_oem(
            "bad",
            center,
            Time("2025-01-01", scale="tdb"),
            Time("2025-01-02", scale="tdb"),
        )


def _vector_result(first_epoch, last_epoch):
    return f"""
Target body name: Mars (499) {{source: mar099}}
Center body name: Earth (399) {{source: DE441}}
Center-site name: BODY CENTER
$$SOE
{first_epoch}, 1, 2, 3, 4, 5, 6,
{last_epoch}, 7, 8, 9, 10, 11, 12,
$$EOE
"""


@pytest.mark.parametrize("time_system", ["TDB", "TT"])
@pytest.mark.parametrize("file_format", ["kvn", "xml"])
def test_horizons_calendar_epochs(monkeypatch, tmp_path, time_system, file_format):
    requested = {}
    result = _vector_result(
        "2460676.500001428, A.D. 2025-Jan-01 00:00:00.1234",
        "2460676.541666667, A.D. 2025-Jan-01 01:00:00.0000",
    )

    def urlopen(url, timeout):
        requested.update(parse_qs(urlsplit(url).query))
        return Response({"result": result})

    monkeypatch.setattr("oem.horizons.urlopen", urlopen)
    scale = time_system.lower()
    start = Time("2025-01-01T00:00:00.1234", scale=scale, precision=4)
    stop = Time("2025-01-01T01:00:00", scale=scale)
    oem = horizons_to_oem("499", "399", start, stop, time_system=time_system)

    assert requested["TIME_TYPE"] == [time_system]
    assert requested["CAL_TYPE"] == ["GREGORIAN"]
    assert oem.segments[0].metadata["TIME_SYSTEM"] == time_system
    path = tmp_path / f"vectors.{file_format}"
    oem.save_as(path, file_format=file_format)
    for message in (oem, OrbitEphemerisMessage.open(path)):
        first, last = message.states
        assert abs((first.epoch - start).sec) < 1e-6
        assert abs((last.epoch - stop).sec) < 1e-6


@pytest.mark.parametrize("time_system", ["TDB", "TT"])
def test_horizons_gregorian_calendar(monkeypatch, time_system):
    result = _vector_result(
        "2299159.541666667, A.D. 1582-Oct-14 01:00:00.0000",
        "2299160.541666667, A.D. 1582-Oct-15 01:00:00.0000",
    )
    monkeypatch.setattr(
        "oem.horizons.urlopen", lambda *args, **kwargs: Response({"result": result})
    )
    start = Time("1582-10-14T01:00:00", scale=time_system.lower())
    stop = Time("1582-10-15T01:00:00", scale=time_system.lower())
    oem = horizons_to_oem(
        "499", "399", start, stop, step_size="1d", time_system=time_system
    )
    first, last = oem.states
    assert abs((first.epoch - start).sec) < 1e-6
    assert abs((last.epoch - stop).sec) < 1e-6


def test_horizons_ut_across_1972(monkeypatch):
    result = _vector_result(
        "2441317.458333333, A.D. 1971-Dec-31 23:00:00.0000",
        "2441317.541666667, A.D. 1972-Jan-01 01:00:00.0000",
    )
    monkeypatch.setattr(
        "oem.horizons.urlopen", lambda *args, **kwargs: Response({"result": result})
    )
    start = Time(2441317.458333333, format="jd", scale="utc")
    stop = Time("1972-01-01T01:00:00", scale="utc")
    oem = horizons_to_oem("499", "399", start, stop, step_size="2h")
    first, last = oem.states
    assert first.epoch == start
    assert abs((last.epoch - stop).sec) < 1e-6


@pytest.mark.parametrize(
    "old, new", [("2025-Jan-01", "invalid"), ("2460676.500000000", "inf")]
)
def test_horizons_rejects_malformed_epochs(monkeypatch, old, new):
    monkeypatch.setattr(
        "oem.horizons.urlopen",
        lambda *args, **kwargs: Response({"result": RESULT.replace(old, new)}),
    )
    with pytest.raises(ValueError, match="malformed vector data"):
        horizons_to_oem(
            "499", "399", Time("2025-01-01"), Time("2025-01-02"), time_system="TT"
        )


def test_horizons_requires_time_instances():
    with pytest.raises(TypeError, match="astropy Time"):
        horizons_to_oem("499", "399", "2025-01-01", "2025-01-02")


def test_horizons_rejects_unknown_time_system():
    with pytest.raises(ValueError, match="time_system must be 'UT', 'TT', or 'TDB'"):
        horizons_to_oem(
            "499",
            "399",
            Time("2025-01-01", scale="utc"),
            Time("2025-01-02", scale="utc"),
            time_system="TAI",
        )
