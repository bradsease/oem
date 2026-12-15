from copy import deepcopy
from itertools import chain
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple, Union

import numpy as np
from astropy.time import Time
from lxml.etree import SubElement

from oem import CURRENT_VERSION
from oem.base import Constraint, ConstraintSpecification
from oem.compare import SegmentCompare
from oem.components.metadata import MetaDataSection
from oem.components.types import Covariance, State
from oem.interp import EphemerisInterpolator
from oem.parsers import COV_XML_KEYS, _PackedRows
from oem.tools import (
    _bulk_parse_epochs,
    _require_increasing_epochs,
    epoch_span_contains,
    format_epoch,
    format_float_scientific,
    require,
    time_range,
)


class ConstrainEphemerisSegmentCovariance(Constraint):
    """Apply constraints to ephemeris segment covariance sections"""

    versions = ["1.0"]

    def func(self, ephemeris_segment: "EphemerisSegment") -> None:
        require(
            ephemeris_segment._covariance_data is None,
            "Covariance data block not supported in OEM v1.0",
        )


class ConstrainEphemerisSegmentStateVectors(Constraint):
    """Apply constraints to ephemeris segment state vectors"""

    versions = ["1.0"]

    def func(self, ephemeris_segment: "EphemerisSegment") -> None:
        require(
            not ephemeris_segment.has_accel,
            "Acceleration is not supported in v1.0 OEMs",
        )


def _process_states(metadata: Any, raw_data_rows: Any) -> Tuple[Any, ...]:
    if isinstance(raw_data_rows, _PackedRows):
        columns = raw_data_rows.columns()
        _require_increasing_epochs(columns[0])
        return columns
    if len(raw_data_rows) == 0:
        raise ValueError("Empty data section.")

    raw_data_columns = tuple(zip(*raw_data_rows))

    epochs = _bulk_parse_epochs(raw_data_columns[0], metadata)
    _require_increasing_epochs(epochs)
    return (tuple(epochs), *raw_data_columns[1:])


def _process_covariances(metadata: Any, raw_data_rows: Any) -> Tuple[Any, ...]:
    if isinstance(raw_data_rows, _PackedRows):
        return raw_data_rows.columns()
    if len(raw_data_rows) == 0:
        raise ValueError("Empty covariance section.")
    raw_data_columns = tuple(zip(*raw_data_rows))
    epochs = tuple(_bulk_parse_epochs(raw_data_columns[0], metadata))
    frames = raw_data_columns[1]
    return (epochs, frames, *raw_data_columns[2:])


def _data_equal(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return left is right
    return (
        len(left) == len(right)
        and len(left[0]) == len(right[0])
        and bool(np.all(left[0] == right[0]))
        and all(np.array_equal(a, b) for a, b in zip(left[1:], right[1:]))
    )


class EphemerisSegment(object):
    """OEM ephemeris segment.

    Container for a single OEM ephemeris segment.
    """

    _constraint_spec = ConstraintSpecification(
        ConstrainEphemerisSegmentCovariance,
        ConstrainEphemerisSegmentStateVectors,
    )

    def __init__(
        self,
        metadata: MetaDataSection,
        state_data: Tuple[Sequence[Any], ...],
        covariance_data: Optional[Tuple[Sequence[Any], ...]] = None,
        version: str = CURRENT_VERSION,
    ) -> None:
        self.version = version
        self.metadata = metadata
        self._state_data = state_data
        self._covariance_data = covariance_data
        self._constraint_spec.apply(self)
        self._interpolator: Optional[EphemerisInterpolator] = None
        self._interpolator_settings: Optional[Tuple[str, int]] = None

    def __call__(self, epoch: Time) -> State:
        if epoch not in self:
            raise ValueError(f"Epoch {epoch} not contained in segment.")
        position, velocity, acceleration = self._get_interpolator()(epoch)
        return State(
            epoch,
            self.metadata["REF_FRAME"],
            self.metadata["CENTER_NAME"],
            position,
            velocity,
            acceleration=acceleration,
            version=self.version,
        )

    def __contains__(self, epoch: Time) -> bool:
        return epoch_span_contains(self.span, epoch)

    def __iter__(self) -> Iterator[State]:
        return self.states

    def __eq__(self, other: object) -> bool:
        return isinstance(other, EphemerisSegment) and (
            self.version == other.version
            and self.metadata == other.metadata
            and _data_equal(self._state_data, other._state_data)
            and _data_equal(self._covariance_data, other._covariance_data)
        )

    def __sub__(self, other: "EphemerisSegment") -> SegmentCompare:
        return SegmentCompare(other, self)

    def __repr__(self) -> str:
        start = str(self.useable_start_time)
        stop = str(self.useable_stop_time)
        return f"EphemerisSegment({start}, {stop})"

    @classmethod
    def _from_raw_data(cls, segment: Any, version: str) -> "EphemerisSegment":
        metadata = MetaDataSection._from_raw_data(segment["header"], version)

        try:
            state_data = _process_states(metadata, segment["data"])
        except Exception:
            raise ValueError("Malformed data section.")

        if segment.get("cov"):
            try:
                cov_data = _process_covariances(metadata, segment["cov"])
            except Exception:
                raise ValueError("Malformed covariance section.")
        else:
            cov_data = None

        return cls(metadata, state_data, cov_data, version=version)

    def _to_string(
        self, format_epoch: Callable[[Time], str], format_float: Callable[[float], str]
    ) -> str:
        lines = self.metadata._to_string() + "\n"
        for epoch, *state in zip(*self._state_data):
            lines += f"{format_epoch(epoch)} "
            lines += " ".join(format_float(entry) for entry in state) + "\n"
        lines += "\n"

        if self._covariance_data:
            lines += "COVARIANCE_START\n"
            for epoch, frame, *cov in zip(*self._covariance_data):
                lines += f"EPOCH = {format_epoch(epoch)}\n"
                if frame != self.metadata["REF_FRAME"]:
                    lines += f"COV_REF_FRAME = {frame}\n"
                lines += f"{format_float_scientific(cov[0])}\n"
                lines += " ".join(format_float_scientific(c) for c in cov[1:3]) + "\n"
                lines += " ".join(format_float_scientific(c) for c in cov[3:6]) + "\n"
                lines += " ".join(format_float_scientific(c) for c in cov[6:10]) + "\n"
                lines += " ".join(format_float_scientific(c) for c in cov[10:15]) + "\n"
                lines += " ".join(format_float_scientific(c) for c in cov[15:]) + "\n"
            lines += "COVARIANCE_STOP\n"
            lines += "\n"

        return lines

    def _to_xml(
        self,
        parent: Any,
        format_epoch: Callable[[Time], str],
        format_float: Callable[[float], str],
    ) -> None:
        self.metadata._to_xml(SubElement(parent, "metadata"))
        data = SubElement(parent, "data")
        fields = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
        for epoch, *state in zip(*self._state_data):
            vector = SubElement(data, "stateVector")
            SubElement(vector, "EPOCH").text = format_epoch(epoch)
            for idx, field in enumerate(fields):
                SubElement(vector, field).text = format_float(state[idx])
            if len(state) == 9:
                for idx, field in enumerate(("X_DDOT", "Y_DDOT", "Z_DDOT")):
                    SubElement(vector, field).text = format_float(state[idx + 6])

        if self._covariance_data:
            for epoch, frame, *cov in zip(*self._covariance_data):
                covdata = SubElement(data, "covarianceMatrix")
                SubElement(covdata, "EPOCH").text = format_epoch(epoch)
                if frame != self.metadata["REF_FRAME"]:
                    SubElement(covdata, "COV_REF_FRAME").text = frame
                for idx, key in enumerate(COV_XML_KEYS):
                    SubElement(covdata, key).text = format_float_scientific(cov[idx])

    def _get_interpolator(self) -> EphemerisInterpolator:
        if "INTERPOLATION" in self.metadata:
            method = self.metadata["INTERPOLATION"]
            order = self.metadata["INTERPOLATION_DEGREE"]
        else:
            method = "LAGRANGE"
            order = 5
        settings = (method.lower(), order)
        if self._interpolator is None or settings != self._interpolator_settings:
            self._interpolator = EphemerisInterpolator(self._state_data, method, order)
            self._interpolator_settings = settings
        return self._interpolator

    def copy(self) -> "EphemerisSegment":
        """Create an independent copy of this instance."""
        return EphemerisSegment(
            self.metadata.copy(),
            deepcopy(self._state_data),
            deepcopy(self._covariance_data) if self.has_covariance else None,
            version=self.version,
        )

    def steps(self, step_size: float) -> Iterator[State]:
        """Sample Segment at the requested time interval.

        Samples are spaced from the useable start time by ``step_size``. The
        useable stop time is always included, so the final interval may be
        shorter when the span is not evenly divisible by ``step_size``.

        Args:
            step_size (float): Requested sample interval in seconds.

        Yields:
            State: Sampled state.

        Examples:
            Sample states in each segment of an OEM at 60-second intervals:

            >>> for segment in oem:
            ...    for state in segment.steps(60):
            ...        pass
        """
        for epoch in time_range(
            self.useable_start_time, self.useable_stop_time, step_size
        ):
            yield self(epoch)

    def resample(self, step_size: float, in_place: bool = False) -> "EphemerisSegment":
        """Resample ephemeris data.

        Replaces the existing ephemeris state data in this EphemerisSegment
        with a new list of states sampled at the desired sampling interval.
        The useable stop time is always included, so the final interval may be
        shorter when the span is not evenly divisible by ``step_size``.

        Args:
            step_size (float): Requested sample interval in seconds.
            in_place (bool, optional): Toggle in-place resampling. Default
                is False.

        Returns:
            EphemerisSegment: Resampled EphemerisSegment. Output is
                an indepdent instance if in_place is True.
        """
        interpolator = self._get_interpolator()

        epochs = time_range(self.useable_start_time, self.useable_stop_time, step_size)

        if in_place:
            states = (
                (
                    epoch,
                    *chain.from_iterable(interpolator(epoch)[: 2 + self.has_accel]),
                )
                for epoch in epochs
            )
            self._state_data = tuple(zip(*states))
            start, stop = self._state_data[0][0], self._state_data[0][-1]
            if self._covariance_data:
                covariance_epochs = Time(self._covariance_data[0])
                start = min(start, covariance_epochs.min())
                stop = max(stop, covariance_epochs.max())
            self.metadata["START_TIME"] = format_epoch(start)
            self.metadata["STOP_TIME"] = format_epoch(stop)
            self._interpolator = None
        else:
            segment = self.copy().resample(step_size, in_place=True)

        return segment if not in_place else self

    @property
    def states(self) -> Iterator[State]:
        """Return list of States in this segment."""
        return (
            State._from_raw_data(entry, self.version, self.metadata)
            for entry in zip(*self._state_data)
        )

    @property
    def covariances(self) -> Union[Iterator[Covariance], Tuple[()]]:
        """Return list of Covariances in this segment."""
        if self._covariance_data:
            return (
                Covariance._from_raw_data(entry, self.version)
                for entry in zip(*self._covariance_data)
            )
        else:
            return ()

    @property
    def has_accel(self) -> bool:
        """Evaluate if segment contains acceleration data."""
        return len(self._state_data) == 10

    @property
    def has_covariance(self) -> bool:
        """Evaluate if segment contains covariance data."""
        return True if self._covariance_data else False

    @property
    def useable_start_time(self) -> Time:
        """Return epoch of start of useable state data range"""
        return self.metadata.useable_start_time

    @property
    def useable_stop_time(self) -> Time:
        """Return epoch of end of useable state data range"""
        return self.metadata.useable_stop_time

    @property
    def span(self) -> Tuple[Time, Time]:
        return (self.useable_start_time, self.useable_stop_time)
