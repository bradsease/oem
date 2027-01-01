from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Iterator, List, Optional, Tuple, cast

import numpy as np

from oem.tools import (
    _find_segment,
    _frame_epochs_equal,
    epoch_span_contains,
    epoch_span_overlap,
    time_range,
)

if TYPE_CHECKING:
    from astropy.time import Time

    from oem.components.metadata import MetaDataSection
    from oem.components.segment import EphemerisSegment
    from oem.components.types import State
    from oem.interface import OrbitEphemerisMessage

REFERENCE_FRAMES = {
    "inertial": ["EME2000", "GCRF", "ICRF", "MCI", "TEME", "TOD"],
    "rotating": [
        "GRC",
        "ITRF2000",
        "ITRF-93",
        "ITRF-97",
        "ITRF1997",
        "ITRF2014",
        "ITRF2020",
        "TDR",
    ],
}


def _compatible_segment_frames(
    origin: "MetaDataSection", target: "MetaDataSection"
) -> bool:
    return (
        origin["REF_FRAME"] == target["REF_FRAME"]
        and origin["CENTER_NAME"] == target["CENTER_NAME"]
        and ("REF_FRAME_EPOCH" in origin) == ("REF_FRAME_EPOCH" in target)
        and (
            "REF_FRAME_EPOCH" not in origin
            or _frame_epochs_equal(origin["REF_FRAME_EPOCH"], target["REF_FRAME_EPOCH"])
        )
    )


class EphemerisCompare(object):
    """Comparison of two OrbitEphemerisMessage.

    Only overlapping segments with identical reference frames, frame epochs,
    and central bodies will be compared. Frame epochs must both be absent or
    represent the same instant. All comparisons are calculated in the segment
    reference frame. Rotating reference frames are not supported for
    velocity-based or RIC comparisons.

    Attributes:
        is_empty (bool): Flag indicating overlap between compared ephemerides.
            Set to True if there is no overlap.
        segments (list): List of SegmentCompare for matching EphemerisSegment
            with overlapping spans.

    Examples:
        A comparison of two ephemerides is simply achieved through either a
        direct call to EphemerisCompare or the subtraction interface on
        the OrbitEphemerisMessage class. In general, the subtraction interface
        is preferred.

        >>> ephemeris1 = OrbitEphemerisMessage.open(file_path1)
        >>> ephemeris2 = OrbitEphemerisMessage.open(file_path2)
        >>> compare = ephemeris2 - ephemeris1

        The EphemerisCompare object supports most of the same basic interfaces
        as OrbitEphemerisMessage. To evaluate the at a particular epoch:

        >>> compare(epoch)

        To iterate through the compare at a fixed interval, use the `.steps`
        method:

        >>> for state_compare in compare.steps(60):
        ...     # Operate on StateCompare
        ...     pass

        For multi-segment ephemerides, iterate over the segment comparisons and
        sample each segment at the desired cadence:

        >>> for segment_compare in compare:
        ...     for state_compare in segment_compare.steps(60):
        ...         # Operate on StateCompare
        ...         pass
    """

    def __init__(
        self, origin: "OrbitEphemerisMessage", target: "OrbitEphemerisMessage"
    ) -> None:
        """Create an EphemerisCompare.

        Args:
            origin (OrbitEphemerisMessage): Ephemeris at the origin of the
                compare frame.
            target (OrbitEphemerisMessage): Ephemeris compared against origin.
        """
        segments = []
        for origin_segment in origin:
            for target_segment in target:
                if not _compatible_segment_frames(
                    origin_segment.metadata, target_segment.metadata
                ):
                    continue
                comparison = SegmentCompare._from_compatible(
                    origin_segment, target_segment
                )
                if not comparison.is_empty:
                    segments.append(comparison)
        self._segments = segments

    def __call__(self, epoch: Time) -> "StateCompare":
        segment = _find_segment(self._segments, epoch)
        if segment is None:
            raise ValueError(f"Epoch {epoch} not contained in EphemerisCompare.")
        return segment(epoch)

    def __iter__(self) -> Iterator["SegmentCompare"]:
        return iter(self._segments)

    def __contains__(self, epoch: Time) -> bool:
        return _find_segment(self._segments, epoch) is not None

    def __repr__(self) -> str:
        return f"EphemerisCompare(segments: {len(self.segments)})"

    def steps(self, step_size: float) -> Iterator["StateCompare"]:
        """Sample EphemerisCompare at the requested time interval.

        Within each segment, samples are spaced from the overlap start time by
        ``step_size``. The overlap stop time is always included, so the final
        interval may be shorter when the span is not evenly divisible by
        ``step_size``.

        Args:
            step_size (float): Requested sample interval in seconds.

        Yields:
            state_compare: Sampled StateCompare.
        """
        for segment in self:
            for state in segment.steps(step_size):
                yield state

    @property
    def is_empty(self) -> bool:
        return len(self._segments) == 0

    @property
    def segments(self) -> List["SegmentCompare"]:
        return self._segments


class SegmentCompare(object):
    """Comparison of two EphemerisSegment.

    Input segments must have identical reference frames, frame epochs, and
    central bodies. Frame epochs must both be absent or represent the same
    instant. All comparisons are calculated in the input segment reference frame.

    Rotating reference frames are not supported for velocity-based or
    RIC comparisons.

    Attributes:
        is_empty (bool): Flag indicating overlap between compared segments. Set
            to True if there is no overlap.
    """

    def __init__(self, origin: "EphemerisSegment", target: "EphemerisSegment") -> None:
        """Create a SegmentCompare.

        Args:
            origin (EphemerisSegment): Segment at the origin of the
                compare frame.
            target (EphemerisSegment): Segment to compare against the
                origin state.
        """
        if not _compatible_segment_frames(origin.metadata, target.metadata):
            raise ValueError(
                "Incompatible states: frame or central body mismatch, "
                "or reference frame epoch mismatch."
            )
        self._span: Optional[Tuple[Time, Time]] = epoch_span_overlap(
            origin.span, target.span
        )
        self._origin = origin
        self._target = target

    @classmethod
    def _from_compatible(
        cls, origin: "EphemerisSegment", target: "EphemerisSegment"
    ) -> "SegmentCompare":
        comparison = cls.__new__(cls)
        comparison._span = epoch_span_overlap(origin.span, target.span)
        comparison._origin = origin
        comparison._target = target
        return comparison

    def __contains__(self, epoch: Time) -> bool:
        return self._span is not None and epoch_span_contains(self._span, epoch)

    def __call__(self, epoch: Time) -> "StateCompare":
        if epoch not in self:
            raise ValueError(f"Epoch {epoch} not contained in SegmentCompare.")
        return self._target(epoch) - self._origin(epoch)

    def __repr__(self) -> str:
        span = cast("Tuple[Time, Time]", self._span)
        return f"SegmentCompare({str(span[0])}, {str(span[1])})"

    def steps(self, step_size: float) -> Iterator["StateCompare"]:
        """Sample SegmentCompare at the requested time interval.

        Samples are spaced from the overlap start time by ``step_size``. The
        overlap stop time is always included, so the final interval may be
        shorter when the span is not evenly divisible by ``step_size``.

        Args:
            step_size (float): Requested sample interval in seconds.

        Yields:
            state_compare: Sampled StateCompare.
        """
        span = cast("Tuple[Time, Time]", self._span)
        for epoch in time_range(*span, step_size):
            yield self(epoch)

    @property
    def is_empty(self) -> bool:
        return self._span is None

    @property
    def start_time(self) -> Time:
        if self.is_empty:
            raise ValueError("This SegmentCompare contains no overlapping state")
        return cast("Tuple[Time, Time]", self._span)[0]

    @property
    def stop_time(self) -> Time:
        if self.is_empty:
            raise ValueError("This SegmentCompare contains no overlapping state")
        return cast("Tuple[Time, Time]", self._span)[1]

    @property
    def span(self) -> Optional[Tuple[Time, Time]]:
        return self._span


class StateCompare(object):
    """Comparison of two Cartesian states.

    Input states must have identical epochs, reference frames, frame epochs,
    and central bodies. Frame epochs must both be absent or represent the same
    instant. All comparisons are calculated in the input state reference frame.

    Rotating reference frames are not supported for velocity-based or
    RIC comparisons.

    RIC velocity uses the origin acceleration to account for orbital-plane
    rotation. If acceleration is absent, the orbital plane is assumed fixed.

    Attributes:
        epoch (Time): Epoch of the state compare.
        range (float): Absolute distance between the two states.
        range_rate (float): Signed rate of change of the distance between the
            two states. Returns zero when the states have identical positions.
        position (ndarray): Relative position vector in the input frame.
        velocity (ndarray): Relative velocity vector in the input frame.
        position_ric (ndarray): Relative position vector in the RIC frame.
        velocity_ric (ndarray): Relative velocity vector in the RIC frame.

    Examples:
        To compare two states, `origin` and `target`, either call the
        StateCompare initializer directly

        >>> compare = StateCompare(origin, target)

        or simply difference the two states

        >>> compare = origin - target
    """

    def __init__(self, origin: "State", target: "State") -> None:
        """Create a StateCompare.

        Args:
            origin (State): State at the origin of the compare frame.
            target (State): State to compare against the origin state.

        Raises:
            ValueError: Incompatible states: epoch, frame, frame epoch, or central
                body mismatch.
        """
        if (
            origin.epoch == target.epoch
            and origin.frame == target.frame
            and origin.center == target.center
            and _frame_epochs_equal(origin.frame_epoch, target.frame_epoch)
        ):
            self._origin = origin
            self._target = target
            if self._origin.frame.upper() in REFERENCE_FRAMES["inertial"]:
                self._inertial = True
            elif self._origin.frame.upper() in REFERENCE_FRAMES["rotating"]:
                self._inertial = False
            else:
                warnings.warn(
                    f"Nonstandard frame: '{self._origin.frame}'. "
                    "Assuming intertial. Override with ._inertial=False",
                    UserWarning,
                )
                self._inertial = True
        else:
            raise ValueError(
                "Incompatible states: epoch, frame, or central body mismatch, "
                "or reference frame epoch mismatch."
            )

    def __repr__(self) -> str:
        return f"StateCompare({str(self.epoch)})"

    def _require_inertial(self) -> None:
        if not self._inertial:
            raise NotImplementedError(
                "Velocity compares not supported for non-inertial frames. "
                "To override, set ._inertial=True."
            )

    def _to_ric(self, vector: np.ndarray) -> np.ndarray:
        self._require_inertial()
        cross_track = np.cross(self._origin.position, self._origin.velocity)
        in_track = np.cross(cross_track, self._origin.position)
        R = np.array(
            [
                self._origin.position / np.linalg.norm(self._origin.position),
                in_track / np.linalg.norm(in_track),
                cross_track / np.linalg.norm(cross_track),
            ]
        )
        return R.dot(vector)

    @property
    def epoch(self) -> Time:
        return self._origin.epoch

    @property
    def range(self) -> float:
        return np.linalg.norm(self._target.position - self._origin.position)

    @property
    def range_rate(self) -> float:
        self._require_inertial()
        relative_position = self.position
        distance = np.linalg.norm(relative_position)
        if distance == 0:
            return 0.0
        return np.dot(relative_position, self.velocity) / distance

    @property
    def position(self) -> np.ndarray:
        return self._target.position - self._origin.position

    @property
    def velocity(self) -> np.ndarray:
        self._require_inertial()
        return self._target.velocity - self._origin.velocity

    @property
    def position_ric(self) -> np.ndarray:
        return self._to_ric(self.position)

    @property
    def velocity_ric(self) -> np.ndarray:
        position = self._origin.position
        angular_momentum = np.cross(position, self._origin.velocity)
        omega = angular_momentum / np.linalg.norm(position) ** 2
        if self._origin.acceleration is not None:
            # Normal acceleration also rotates the RIC frame about its radial axis.
            omega += (
                position
                * np.dot(self._origin.acceleration, angular_momentum)
                / np.dot(angular_momentum, angular_momentum)
            )
        w = self._to_ric(omega)
        return self._to_ric(self.velocity) - np.cross(w, self.position_ric)
