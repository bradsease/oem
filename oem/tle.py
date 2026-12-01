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
from sgp4.api import SGP4_ERRORS, Satrec, jday

from oem import OrbitEphemerisMessage
from oem.components import EphemerisSegment, HeaderSection, MetaDataSection
from oem.tools import time_range


def _build_header() -> HeaderSection:
    return HeaderSection(
        {
            "CCSDS_OEM_VERS": "2.0",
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
    return MetaDataSection(
        {
            "OBJECT_NAME": (
                object_name if object_name is not None else str(satrec.satnum)
            ),
            "OBJECT_ID": object_id if object_id is not None else str(satrec.satnum),
            "CENTER_NAME": "EARTH",
            "REF_FRAME": frame.upper(),
            "TIME_SYSTEM": "UTC",
            "START_TIME": start_epoch.isot,
            "STOP_TIME": stop_epoch.isot,
        }
    )


def _build_segment(
    satrec: Satrec,
    start_epoch: Time,
    stop_epoch: Time,
    step: float,
    frame: str,
    object_name: Optional[str] = None,
    object_id: Optional[str] = None,
) -> EphemerisSegment:
    start_epoch = start_epoch.utc
    stop_epoch = stop_epoch.utc
    epoch_range = list(time_range(start_epoch, stop_epoch, step))
    position, velocity = _sample_tle_at_epoch_array(satrec, epoch_range, frame)
    return EphemerisSegment(
        _build_metadata(satrec, start_epoch, stop_epoch, frame, object_name, object_id),
        (epoch_range, *zip(*position), *zip(*velocity)),
    )


def _build_oem(
    satrec: Satrec,
    start_epoch: Time,
    stop_epoch: Time,
    step: float,
    frame: str,
    object_name: Optional[str] = None,
    object_id: Optional[str] = None,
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
            )
        ],
    )


def _sample_tle_at_epoch_array(
    satrec: Satrec, epochs: Sequence[Time], frame: str
) -> Tuple[np.ndarray, np.ndarray]:
    if frame not in ("TEME", "ICRF"):
        raise ValueError(f"Unsupported frame: {frame}")
    # SGP4 element initialization converts UTC calendar fields directly with
    # jday, so the same convention must be used here. Astropy's utc.jd1/jd2
    # instead follows the leap-second-aware UTC timeline, which disagrees
    # with that convention throughout any day containing a leap second.
    jd_pairs = []
    for epoch in epochs:
        year, month, day, hour, minute, second = epoch.utc.to_value("ymdhms")
        jd_pairs.append(jday(year, month, day, hour, minute, second))
    jd1 = np.array([pair[0] for pair in jd_pairs])
    jd2 = np.array([pair[1] for pair in jd_pairs])
    err, r, v = satrec.sgp4_array(jd1, jd2)
    if any(err):
        detail = SGP4_ERRORS.get(err[0], "unknown error")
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
