"""Create OEMs from JPL Horizons vector ephemerides."""

import csv
import io
import json
import re
from math import isfinite
from typing import Dict, Tuple, cast
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from astropy.time import Time

from oem import CURRENT_VERSION, OrbitEphemerisMessage
from oem.components import EphemerisSegment, HeaderSection, MetaDataSection

HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
TIME_SYSTEMS: Dict[str, Tuple[str, str, str]] = {
    "UT": ("UT", "utc", "UTC"),
    "TT": ("TT", "tt", "TT"),
    "TDB": ("TDB", "tdb", "TDB"),
}
_GREGORIAN_START_JD = 2299160.5  # 1582-10-15 in Horizons' mixed calendar
_UTC_LEAP_SECOND_ERA_JD = 2441317.5  # 1972-01-01
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_CALENDAR_EPOCH = re.compile(
    r"A\.D\.\s+(\d{4})-([A-Za-z]{3})-(\d{2})\s+(\d{2}:\d{2}:\d{2}(?:\.\d+)?)"
)
VectorData = Tuple[
    Time,
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[float, ...],
    Tuple[float, ...],
]


def _quoted(value: str) -> str:
    return f"'{value}'"


def _body_details(result: str, label: str, fallback: str) -> Tuple[str, str]:
    match = re.search(rf"^{label}:[ \t]*([^\r\n]+?)[ \t]+\{{", result, re.MULTILINE)
    if not match:
        return fallback, fallback

    description = match.group(1).strip()
    match = re.match(r"(.+?)\s+\(([^)]+)\)$", description)
    if match:
        return match.group(1), match.group(2)
    return description, fallback


def _center_name(result: str) -> str:
    """Identify the actual vector origin using Horizons response metadata."""
    body_name, _ = _body_details(result, "Center body name", "")
    site = re.search(r"^Center-site name:[ \t]*([^\r\n]*)", result, re.MULTILINE)
    if not body_name or not site or not site.group(1).strip():
        raise ValueError("Horizons response does not identify the coordinate origin.")

    site_name = " ".join(site.group(1).split())
    if site_name.upper() in ("BODY CENTER", "GEOCENTRIC"):
        return body_name.upper()

    coordinates = re.search(
        r"^Center cylindric:[ \t]*([^{}\r\n]*)", result, re.MULTILINE
    )
    try:
        if not coordinates:
            raise ValueError
        values = tuple(float(value) for value in coordinates.group(1).split(","))
        if len(values) != 3 or not all(isfinite(value) for value in values):
            raise ValueError
    except ValueError:
        raise ValueError("Horizons response has missing or malformed site coordinates.")

    # Include the coordinates so distinct USER DEFINED sites cannot share an origin.
    # Normalize equivalent number spellings, including negative zero.
    longitude, radius, height = (str(value + 0.0) for value in values)
    return (
        f"{body_name}: {site_name} "
        f"(cylindrical: {longitude} deg, {radius} km, {height} km)"
    )


def _calendar_epoch(calendar_date: str) -> str:
    match = _CALENDAR_EPOCH.fullmatch(calendar_date.strip())
    if match is None:
        raise ValueError("Invalid Horizons calendar epoch.")
    year, month_name, day, clock = match.groups()
    month = _MONTHS.index(month_name.title()) + 1
    return f"{year}-{month:02d}-{day}T{clock}"


def _vector_epochs(
    julian_dates: Tuple[float, ...], calendar_dates: Tuple[str, ...], time_scale: str
) -> Time:
    # Keep JD for pre-1972 UT and for dates in Horizons' Julian calendar.
    cutoff = _UTC_LEAP_SECOND_ERA_JD if time_scale == "utc" else _GREGORIAN_START_JD
    jd = np.asarray(julian_dates)
    if not np.isfinite(jd).all():
        raise ValueError("Invalid Horizons Julian date.")
    use_calendar = jd >= cutoff

    # The JD field is rounded and uses a different convention on UTC leap-second days.
    dates = [
        _calendar_epoch(date) for date, use in zip(calendar_dates, use_calendar) if use
    ]
    if use_calendar.all():
        return Time(dates, format="isot", scale=time_scale, precision=6)

    epochs = Time(jd, format="jd", scale=time_scale, precision=6)
    if dates:
        epochs[use_calendar] = Time(dates, format="isot", scale=time_scale, precision=6)
    return epochs


def _parse_vectors(result: str, time_scale: str) -> VectorData:
    try:
        data = result.split("$$SOE", 1)[1].split("$$EOE", 1)[0]
    except IndexError:
        raise ValueError("Horizons response does not contain vector data.")

    rows = []
    try:
        for row in csv.reader(io.StringIO(data), skipinitialspace=True):
            if row:
                if len(row) < 8:
                    raise ValueError
                rows.append((float(row[0]), row[1], *map(float, row[2:8])))
        if rows:
            julian_dates, calendar_dates, *vectors = zip(*rows)
            epochs = _vector_epochs(julian_dates, calendar_dates, time_scale)
            return cast(VectorData, (epochs, *vectors))
    except (IndexError, ValueError):
        raise ValueError("Horizons returned malformed vector data.")

    raise ValueError("Horizons returned no vector data.")


def _request_vectors(
    target: str,
    center: str,
    start_epoch: Time,
    stop_epoch: Time,
    step_size: str,
    time_system: Tuple[str, str, str],
    timeout: float,
) -> str:
    if "@" not in center:
        center = f"500@{center}"

    parameters = {
        "format": "json",
        "COMMAND": _quoted(target),
        "OBJ_DATA": "YES",
        "MAKE_EPHEM": "YES",
        "EPHEM_TYPE": "VECTORS",
        "CENTER": _quoted(center),
        "START_TIME": _quoted(getattr(start_epoch, time_system[1]).isot),
        "STOP_TIME": _quoted(getattr(stop_epoch, time_system[1]).isot),
        "STEP_SIZE": _quoted(step_size),
        "TIME_TYPE": time_system[0],
        "TIME_DIGITS": "FRACSEC",
        "REF_PLANE": "FRAME",
        "REF_SYSTEM": "ICRF",
        "OUT_UNITS": "KM-S",
        "VEC_TABLE": "2",
        "VEC_CORR": "NONE",
        "VEC_LABELS": "NO",
        "CSV_FORMAT": "YES",
        "CAL_FORMAT": "JD",
    }
    url = f"{HORIZONS_URL}?{urlencode(parameters)}"
    with urlopen(url, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if "error" in payload:
        raise ValueError(f"Horizons API error: {payload['error']}")
    return payload["result"]


def horizons_to_oem(
    target: str,
    center: str,
    start_epoch: Time,
    stop_epoch: Time,
    step_size: str = "1h",
    time_system: str = "UT",
    timeout: float = 30,
) -> OrbitEphemerisMessage:
    """Create an OEM 3.0 from a JPL Horizons vector ephemeris.

    Args:
        target (str): Horizons target selection, such as ``"499"`` for Mars.
            Use Horizons selection syntax for small bodies, for example ``"1;"``
            for Ceres.
        center (str): Horizons central-body ID, such as ``"399"`` for Earth.
            Body-center specifications such as ``"500@399"``, ``"@399"``,
            ``"g@399"``, or ``"geo@399"`` and site specifications such as
            ``"568@399"`` for Mauna Kea are also accepted.
        start_epoch (Time): Start of the requested ephemeris.
        stop_epoch (Time): End of the requested ephemeris.
        step_size (str, optional): Horizons output step size, such as ``"1h"``
            or ``"1d"``. Default is ``"1h"``.
        time_system (str, optional): Horizons output time system, ``"UT"``,
            ``"TT"``, or ``"TDB"``. Default is ``"UT"``.
        timeout (float, optional): HTTP request timeout in seconds. Default is 30.

    Returns:
        OrbitEphemerisMessage: An ICRF OEM 3.0 with position in kilometers and
        velocity in kilometers per second, using the selected time system.
        Body-centered vectors use the uppercase body name as CENTER_NAME.
        Site-relative vectors use
        ``body: site (cylindrical: longitude deg, radius km, height km)``
        from the response, with east longitude and body-fixed cylindrical
        coordinates. Vectors are not translated or rotated.

    Raises:
        TypeError: Start or stop epoch is not an astropy Time instance.
        ValueError: Horizons rejects the request, returns malformed data, or
            does not identify the coordinate origin and required site coordinates.
    """
    if not isinstance(start_epoch, Time) or not isinstance(stop_epoch, Time):
        raise TypeError("start_epoch and stop_epoch must be astropy Time instances.")
    if start_epoch > stop_epoch:
        raise ValueError("start_epoch must not be after stop_epoch.")
    try:
        time_system_data = TIME_SYSTEMS[time_system.upper()]
    except (AttributeError, KeyError):
        raise ValueError("time_system must be 'UT', 'TT', or 'TDB'.")

    result = _request_vectors(
        str(target),
        str(center),
        start_epoch,
        stop_epoch,
        str(step_size),
        time_system_data,
        timeout,
    )
    state_data = _parse_vectors(result, time_system_data[1])
    object_name, object_id = _body_details(result, "Target body name", str(target))
    center_name = _center_name(result)
    start_time, stop_time = state_data[0][0], state_data[0][-1]

    metadata = MetaDataSection(
        {
            "OBJECT_NAME": object_name,
            "OBJECT_ID": object_id,
            "CENTER_NAME": center_name,
            "REF_FRAME": "ICRF",
            "TIME_SYSTEM": time_system_data[2],
            "START_TIME": start_time.isot,
            "STOP_TIME": stop_time.isot,
        }
    )
    header = HeaderSection(
        {
            "CCSDS_OEM_VERS": CURRENT_VERSION,
            "CREATION_DATE": Time.now().isot,
            "ORIGINATOR": "NASA/JPL Horizons",
        }
    )
    return OrbitEphemerisMessage(header, [EphemerisSegment(metadata, state_data)])
