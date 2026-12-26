import numpy as np
from typing import Optional, Sequence, Tuple
from astropy import units as u
from astropy.coordinates import (
    GCRS,
    TEME,
    CartesianDifferential,
    CartesianRepresentation,
)
from astropy.time import Time
from erfa import jd2cal
from sgp4.api import SGP4_ERRORS, Satrec

from oem import OrbitEphemerisMessage
from oem.components import EphemerisSegment, HeaderSection, MetaDataSection
from oem.tools import _format_epoch_bounds, time_range

_OEM_VERSION = "2.0"


def _build_header() -> HeaderSection:
    return HeaderSection(
        {
            "CCSDS_OEM_VERS": _OEM_VERSION,
            "CREATION_DATE": Time.now().isot,
            "ORIGINATOR": "OEM-Python",
        }
    )


def _build_metadata(
    satrec: Satrec,
    start_epoch: Time,
    stop_epoch: Time,
    frame: str,
    object_name: Optional[str] = None,
    object_id: Optional[str] = None,
) -> MetaDataSection:
    start_time, stop_time = _format_epoch_bounds(start_epoch, stop_epoch)
    return MetaDataSection(
        {
            "OBJECT_NAME": (
                object_name if object_name is not None else str(satrec.satnum)
            ),
            "OBJECT_ID": object_id if object_id is not None else str(satrec.satnum),
            "CENTER_NAME": "EARTH",
            "REF_FRAME": frame.upper(),
            "TIME_SYSTEM": "UTC",
            "START_TIME": start_time,
            "STOP_TIME": stop_time,
        },
        version=_OEM_VERSION,
    )


def _build_segment(
    satrec: Satrec,
    start_epoch: Time,
    stop_epoch: Time,
    step: float,
    frame: str,
    object_name: Optional[str] = None,
    object_id: Optional[str] = None,
    element_epoch: Optional[Time] = None,
) -> EphemerisSegment:
    start_epoch = Time(start_epoch.utc, precision=6)
    stop_epoch = Time(stop_epoch.utc, precision=6)
    epoch_range = list(time_range(start_epoch, stop_epoch, step))
    position, velocity = _sample_tle_at_epoch_array(
        satrec, epoch_range, frame, element_epoch=element_epoch
    )
    return EphemerisSegment(
        _build_metadata(satrec, start_epoch, stop_epoch, frame, object_name, object_id),
        (epoch_range, *zip(*position), *zip(*velocity)),
        version=_OEM_VERSION,
    )


def _build_oem(
    satrec: Satrec,
    start_epoch: Time,
    stop_epoch: Time,
    step: float,
    frame: str,
    object_name: Optional[str] = None,
    object_id: Optional[str] = None,
    element_epoch: Optional[Time] = None,
) -> OrbitEphemerisMessage:
    return OrbitEphemerisMessage(
        _build_header(),
        [
            _build_segment(
                satrec,
                start_epoch,
                stop_epoch,
                step,
                frame,
                object_name,
                object_id,
                element_epoch=element_epoch,
            )
        ],
    )


def _sample_tle_at_epoch_array(
    satrec: Satrec,
    epochs: Sequence[Time],
    frame: str,
    element_epoch: Optional[Time] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if frame not in ("TEME", "ICRF"):
        raise ValueError(f"Unsupported frame: {frame}")
    # SGP4 propagates in minutes since the element epoch. Compute that interval
    # as true elapsed time on the UTC timeline (leap-second aware), so samples
    # stay continuous through a leap second. The element epoch itself is stored
    # by SGP4 as a uniform/calendar JD, not a UTC quasi-JD. Convert both parts
    # to calendar fields before constructing UTC, preserving precision and
    # handling non-midnight first parts or fractions outside [0, 1).
    # OMM can supply the original UTC epoch, including second 60, which the
    # uniform SGP4 timestamp cannot distinguish from the following midnight.
    if element_epoch is None:
        year, month, day, day_fraction = jd2cal(satrec.jdsatepoch, satrec.jdsatepochF)
        day_seconds = day_fraction * 86400.0
        hour = int(day_seconds // 3600)
        minute = int(day_seconds % 3600 // 60)
        second = day_seconds % 60
        element_epoch = Time(
            {
                "year": year,
                "month": month,
                "day": day,
                "hour": hour,
                "minute": minute,
                "second": second,
            },
            scale="utc",
        )
    elapsed_minutes = np.array(
        [(epoch.utc - element_epoch).to_value(u.min) for epoch in epochs]
    )
    jd1 = np.full(len(elapsed_minutes), satrec.jdsatepoch)
    jd2 = satrec.jdsatepochF + elapsed_minutes / 1440.0
    err, r, v = satrec.sgp4_array(jd1, jd2)
    failed = np.flatnonzero(err)
    if failed.size:
        detail = SGP4_ERRORS.get(err[failed[0]], "unknown error")
        raise ValueError(f"SGP4 propagation failed: {detail}")
    else:
        teme_p = CartesianRepresentation(r.T * u.km)
        teme_v = CartesianDifferential(v.T * u.km / u.s)
        states = TEME(teme_p.with_differentials(teme_v), obstime=epochs)
        if frame == "ICRF":
            states = states.transform_to(GCRS(obstime=epochs))
        return (
            states.cartesian.get_xyz().value.T,
            states.cartesian.differentials["s"].get_d_xyz().value.T,
        )


def tle_to_oem(
    tle: Sequence[str],
    start_epoch: Time,
    stop_epoch: Time,
    step: float,
    frame: str = "ICRF",
) -> OrbitEphemerisMessage:
    """Create an OEM instance from a Two-Line Element set.

    The output central-body name is ``EARTH``.

    Args:
        tle (list of str): List of two or three line element strings.
        start_epoch (Time): Output OEM start time.
        stop_epoch (Time): Output OEM stop time.
        step (float): Requested sample interval in seconds. The stop epoch is
            always included, so the final interval may be shorter when the
            span is not evenly divisible by ``step``.
        frame (str, optional): Desired output frame. Currently supported
            options are "ICRF" and "TEME". Default is "ICRF".

    Returns:
        oem (OrbitEphemerisMessage): Converted OEM instance.

    Raises:
        ValueError: Unsupported frame.
    """
    satrec = Satrec.twoline2rv(*tle[-2:])
    return satrec_to_oem(satrec, start_epoch, stop_epoch, step, frame=frame)


def satrec_to_oem(
    satrec: Satrec,
    start_epoch: Time,
    stop_epoch: Time,
    step: float,
    frame: str = "ICRF",
) -> OrbitEphemerisMessage:
    """Create an OEM instance from an sgp4.api.Satrec instance.

    The output central-body name is ``EARTH``.

    Args:
        satrec (Satrec): Satrec instance containing desired TLE.
        start_epoch (Time): Output OEM start time.
        stop_epoch (Time): Output OEM stop time.
        step (float): Requested sample interval in seconds. The stop epoch is
            always included, so the final interval may be shorter when the
            span is not evenly divisible by ``step``.
        frame (str, optional): Desired output frame. Currently supported
            options are "ICRF" and "TEME". Default is "ICRF".

    Returns:
        oem (OrbitEphemerisMessage): Converted OEM instance.

    Raises:
        ValueError: Unsupported frame.
    """
    return _build_oem(satrec, start_epoch, stop_epoch, step, frame)
