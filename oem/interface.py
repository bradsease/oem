import datetime as dt
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple, Union

from astropy.time import Time
from lxml.etree import Element, ElementTree, SubElement

from oem import CURRENT_VERSION, components
from oem.base import Constraint, ConstraintSpecification, HeaderField
from oem.compare import EphemerisCompare
from oem.parsers import parse_kvn_oem, parse_xml_oem
from oem.tools import (
    _find_segment,
    _format_epoch_bounds,
    _frame_epochs_equal,
    _open,
    _require_increasing_epochs,
    format_epoch,
    format_float_decimal,
    format_float_scientific,
    is_kvn,
    require,
)

NUMBER_FORMATERS: Dict[str, Callable[[float], str]] = {
    "scientific": format_float_scientific,
    "fixed_cm": format_float_decimal,
}

EPOCH_FORMATERS: Dict[str, Callable[[Time], str]] = {
    "iso": format_epoch,
}


def _normalize_fields(fields: Dict[str, Any]) -> Dict[str, Any]:
    normalized = {}
    for key, value in fields.items():
        field = key.upper()
        if field in normalized:
            raise TypeError(f"OEM field provided more than once: {field!r}")
        normalized[field] = value
    return normalized


def _format_fields(
    fields: Dict[str, Any], field_spec: Dict[str, HeaderField]
) -> Dict[str, str]:
    """Format constructor fields in CCSDS specification order."""
    return {
        key: (
            fields[key]
            if isinstance(fields[key], str)
            else specification.formatter(fields[key])
        )
        for key, specification in field_spec.items()
        if key in fields
    }


def _split_fields(fields: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    header = {}
    metadata = {}
    for key, value in _normalize_fields(fields).items():
        if key in components.HeaderSection._field_spec:
            header[key] = value
        elif key in components.MetaDataSection._field_spec:
            metadata[key] = value
        else:
            raise TypeError(f"Unknown OEM field: {key!r}")
    return header, metadata


class ConstrainOemTimeSystem(Constraint):
    """Apply constraints to OEM TIME_SYSTEM."""

    versions = ["*"]

    def func(self, oem: "OrbitEphemerisMessage") -> None:
        time_system = None
        for segment in oem:
            if time_system is None:
                time_system = segment.metadata["TIME_SYSTEM"]
            else:
                require(
                    segment.metadata["TIME_SYSTEM"] == time_system,
                    "TIME_SYSTEM not fixed in OEM",
                )


class ConstrainOemObject(Constraint):
    """Apply constraint to OEM OBJECT_NAME and OBJECT_ID."""

    versions = ["*"]

    def func(self, oem: "OrbitEphemerisMessage") -> None:
        object_name = oem._segments[0].metadata["OBJECT_NAME"]
        object_id = oem._segments[0].metadata["OBJECT_ID"]
        for segment in oem:
            require(
                segment.metadata["OBJECT_NAME"] == object_name,
                "OBJECT_NAME not fixed in OEM",
            )
            require(
                segment.metadata["OBJECT_ID"] == object_id, "OBJECT_ID not fixed in OEM"
            )


class ConstrainOemStates(Constraint):
    """Apply constraints to OEM data sections"""

    versions = ["*"]

    def func(self, oem: "OrbitEphemerisMessage") -> None:
        if oem.version == "1.0":
            self.v1_0(oem)
        else:
            self.v2_0(oem)

    def v1_0(self, oem: "OrbitEphemerisMessage") -> None:
        require(
            all(
                (
                    oem._segments[idx].metadata["STOP_TIME"]
                    <= oem._segments[idx + 1].metadata["START_TIME"]
                )
                for idx in range(len(oem._segments) - 1)
            ),
            "Data section state epochs overlap",
        )

    def v2_0(self, oem: "OrbitEphemerisMessage") -> None:
        require(
            all(
                (
                    oem._segments[idx].useable_stop_time
                    <= oem._segments[idx + 1].useable_start_time
                )
                for idx in range(len(oem._segments) - 1)
            ),
            "Data section state epochs overlap",
        )


class OrbitEphemerisMessage(object):
    """Python representation of an Orbit Ephemeris Message.

    This class provides the primary interface between the OEM module and an
    OEM file.

    Attributes:
        header (HeaderSection): Object containing the OEM header section.

    Examples:
        The `OrbitEphemerisMessage` class can load directly from a file:

        >>> ephemeris = OrbitEphemerisMessage.open(file_path)

        An OEM is made up of one or more data segments available through an
        iterator:

        >>> for segment in ephemeris:
        ...     for state in segment:
        ...         # Iterate through states
        ...         pass
        ...     for covariance in segment.covariances:
        ...         # Iterate through covariances
        ...         pass

        It is also possible to iterate through the states and covariances in
        all segments with the `.states` and `.covariances` properties.

        To determine if a particular epoch is contained in the useable time
        range of any of the segments in an ephemeris, use `in`:

        >>> epoch in ephemeris
        True

        To sample a state at an arbitrary epoch, simply call the ephemeris with
        an astropy Time object

        >>> epoch = Time("2020-01-01T00:00:00", scale="utc")
        >>> ephemeris(epoch)
        State(2020-01-01T00:00:00.000)

        Note that this type of sampling is only supported if the time system of
        the target ephemeris is supported by astropy Time objects.

        The `save_as` method enables saving of copies of an OEM in both KVN and
        XML formats.

        >>> oem.save_as("new.oem", file_format="xml")

        To convert directly between KVN and XML formats, use the `convert`
        class method. For example, to convert a KVN OEM to XML:

        >>> oem.convert("input.oem", "output.oem", "xml")
    """

    _constraint_spec = ConstraintSpecification(
        ConstrainOemTimeSystem, ConstrainOemObject, ConstrainOemStates
    )

    def __init__(
        self,
        header: "components.HeaderSection",
        segments: List["components.EphemerisSegment"],
    ) -> None:
        """Create an Orbit Ephemeris Message.

        Args:
            header (HeaderSection): Object containing the OEM header section.
            segments (list): List of OEM EphemerisSegments.
        """
        self.header = header
        self.version = self.header["CCSDS_OEM_VERS"]
        self._segments = segments
        self._constraint_spec.apply(self)

    def __call__(self, epoch: Time) -> "components.State":
        segment = _find_segment(self._segments, epoch)
        if segment is None:
            raise ValueError(f"Epoch {epoch} not contained in this ephemeris.")
        return segment(epoch)

    def __iter__(self) -> Iterator["components.EphemerisSegment"]:
        return iter(self._segments)

    def __contains__(self, epoch: Time) -> bool:
        return _find_segment(self._segments, epoch) is not None

    def __eq__(self, other: object) -> bool:
        return isinstance(other, OrbitEphemerisMessage) and (
            self.version == other.version
            and self.header == other.header
            and len(self._segments) == len(other._segments)
            and all(
                this_segment == other_segment
                for this_segment, other_segment in zip(self._segments, other._segments)
            )
        )

    def __sub__(self, other: "OrbitEphemerisMessage") -> EphemerisCompare:
        return EphemerisCompare(other, self)

    def __repr__(self) -> str:
        return f"OrbitEphemerisMessage(v{self.version})"

    @classmethod
    def _from_kvn_oem(cls, file_path: Union[str, Path]) -> "OrbitEphemerisMessage":
        with _open(file_path, "rt") as ephem_file:
            return cls._from_raw_data(parse_kvn_oem(ephem_file))

    @classmethod
    def _from_xml_oem(cls, file_path: Union[str, Path]) -> "OrbitEphemerisMessage":
        with _open(file_path, "rt") as ephem_file:
            return cls._from_raw_data(parse_xml_oem(ephem_file))

    @classmethod
    def _from_raw_data(
        cls, data: Tuple[Dict[str, str], List[Dict[str, Any]]]
    ) -> "OrbitEphemerisMessage":
        raw_header, raw_segments = data
        header = components.HeaderSection._from_raw_data(raw_header)
        segments = [
            components.EphemerisSegment._from_raw_data(raw_segment, header.version)
            for raw_segment in raw_segments
        ]
        return cls(header, segments)

    @classmethod
    def from_states(
        cls,
        states: Iterable[components.State],
        *,
        covariances: Optional[Iterable[components.Covariance]] = None,
        **fields: Any,
    ) -> "OrbitEphemerisMessage":
        """Create a single-segment OEM from state and covariance objects.

        Header and metadata fields may be supplied as case-insensitive keyword
        arguments using either CCSDS names or their snake-case equivalents.
        The center, reference frame, frame epoch, time system, and data bounds
        are inferred from the data when omitted. Declared state frame epochs
        must match the segment frame epoch.

        Args:
            states (iterable): Ordered iterable of State objects.
            covariances (iterable, optional): Iterable of Covariance objects.
            **fields: OEM header and segment metadata fields.

        Returns:
            OrbitEphemerisMessage: New single-segment OEM instance.
        """
        states = tuple(states)
        if not states:
            raise ValueError("Cannot create an OEM without states")
        first = states[0]
        covariances = tuple(covariances) if covariances is not None else ()

        try:
            state_time_system = first.epoch.scale.upper()
            if covariances:
                covariances[0].epoch.scale
        except AttributeError:
            raise TypeError("State and covariance epochs must be Astropy Time objects")

        header_fields, metadata_fields = _split_fields(fields)
        version = str(header_fields.get("CCSDS_OEM_VERS", CURRENT_VERSION))

        metadata_fields.setdefault("TIME_SYSTEM", state_time_system)
        frame_epochs = [
            state.frame_epoch for state in states if state.frame_epoch is not None
        ]
        if frame_epochs:
            metadata_fields.setdefault("REF_FRAME_EPOCH", frame_epochs[0])

        time_system = str(metadata_fields["TIME_SYSTEM"]).lower()
        require(
            time_system in Time.SCALES,
            f"Unsupported TIME_SYSTEM: {metadata_fields['TIME_SYSTEM']!r}",
        )
        state_epochs = tuple(getattr(state.epoch, time_system) for state in states)
        covariance_epochs = tuple(
            getattr(covariance.epoch, time_system) for covariance in covariances
        )

        data_epochs = list(state_epochs)
        data_epochs.extend(covariance_epochs)
        start_time = min(data_epochs)
        stop_time = max(data_epochs)
        for key, attribute in (("CENTER_NAME", "center"), ("REF_FRAME", "frame")):
            metadata_fields.setdefault(key, getattr(first, attribute))
            require(
                all(
                    getattr(state, attribute) == metadata_fields[key]
                    for state in states
                ),
                f"State {attribute} must match {key} for all states",
            )
        start_text, stop_text = _format_epoch_bounds(start_time, stop_time)
        metadata_fields.setdefault("START_TIME", start_text)
        metadata_fields.setdefault("STOP_TIME", stop_text)
        if start_time < state_epochs[0] or stop_time > state_epochs[-1]:
            usable_start, usable_stop = _format_epoch_bounds(
                state_epochs[0], state_epochs[-1]
            )
            metadata_fields.setdefault("USEABLE_START_TIME", usable_start)
            metadata_fields.setdefault("USEABLE_STOP_TIME", usable_stop)

        for key in (
            "START_TIME",
            "STOP_TIME",
            "USEABLE_START_TIME",
            "USEABLE_STOP_TIME",
            "REF_FRAME_EPOCH",
        ):
            if key in metadata_fields and isinstance(metadata_fields[key], Time):
                metadata_fields[key] = getattr(metadata_fields[key], time_system)
        expected_frame_epoch = metadata_fields.get("REF_FRAME_EPOCH")
        metadata_fields = _format_fields(
            metadata_fields, components.MetaDataSection._field_spec
        )
        metadata = components.MetaDataSection(metadata_fields, version=version)
        if frame_epochs:
            metadata_frame_epoch = (
                expected_frame_epoch
                if isinstance(expected_frame_epoch, Time)
                else metadata["REF_FRAME_EPOCH"]
            )
            require(
                all(
                    _frame_epochs_equal(epoch, metadata_frame_epoch)
                    for epoch in frame_epochs
                ),
                "State frame epochs must match REF_FRAME_EPOCH for all states",
            )

        state_rows = tuple(
            (epoch, *state.vector) for epoch, state in zip(state_epochs, states)
        )
        if any(len(row) != len(state_rows[0]) for row in state_rows[1:]):
            raise ValueError("States cannot mix acceleration data within a segment")
        state_data = tuple(zip(*state_rows))

        covariance_rows = (
            (
                epoch,
                covariance.frame,
                *(
                    covariance.matrix[row, column]
                    for row in range(6)
                    for column in range(row + 1)
                ),
            )
            for epoch, covariance in zip(covariance_epochs, covariances)
        )
        covariance_data = tuple(zip(*covariance_rows)) if covariances else None

        segment = components.EphemerisSegment(
            metadata, state_data, covariance_data, version=version
        )
        return cls.from_segments([segment], **header_fields)

    @classmethod
    def from_segments(
        cls, segments: Iterable[components.EphemerisSegment], **fields: Any
    ) -> "OrbitEphemerisMessage":
        """Create an OEM from existing ephemeris segments.

        Header fields may be supplied as case-insensitive keyword arguments
        using either CCSDS names or their snake-case equivalents. The creation
        date defaults to the current time and the version is inferred from the
        segments.

        Args:
            segments (iterable): Iterable of EphemerisSegment objects.
            **fields: OEM header fields.

        Returns:
            OrbitEphemerisMessage: New OEM instance.
        """
        segments = list(segments)
        if not segments:
            raise ValueError("Cannot create an OEM without segments")

        header_fields, metadata_fields = _split_fields(fields)
        if metadata_fields:
            field = next(iter(metadata_fields))
            raise TypeError(
                f"Segment metadata is not accepted by from_segments: {field!r}"
            )

        versions = {segment.version for segment in segments}
        if len(versions) != 1:
            raise ValueError("All segments in an OEM must use the same version")
        version = versions.pop()
        if "CCSDS_OEM_VERS" in header_fields:
            if str(header_fields["CCSDS_OEM_VERS"]) != version:
                raise ValueError("version conflicts with the segment version")
        else:
            header_fields["CCSDS_OEM_VERS"] = version

        for segment in segments:
            _require_increasing_epochs(segment._state_data[0])

        header_fields.setdefault("CREATION_DATE", Time.now())
        if isinstance(header_fields["CREATION_DATE"], (Time, dt.datetime)):
            header_fields["CREATION_DATE"] = Time(header_fields["CREATION_DATE"]).utc
        header_fields = _format_fields(
            header_fields, components.HeaderSection._field_spec
        )
        return cls(components.HeaderSection(header_fields), segments)

    @classmethod
    def open(cls, file_path: Union[str, Path]) -> "OrbitEphemerisMessage":
        """Open an Orbit Ephemeris Message file.

        This method supports both KVN and XML formats.

        Args:
            file_path (str or Path): Path of file to read.

        Returns:
            OrbitEphemerisMessage: New OEM instance.
        """
        if is_kvn(file_path):
            oem = cls._from_kvn_oem(file_path)
        else:
            oem = cls._from_xml_oem(file_path)
        return oem

    @classmethod
    def convert(
        cls,
        in_file_path: Union[str, Path],
        out_file_path: Union[str, Path],
        file_format: str,
        **save_args: Any,
    ) -> None:
        """Convert an OEM to a particular file format.

        This method will succeed and produce an output file even if the input
        file is already in the desired format. Comments are not preserved.

        Args:
            in_file_path (str or Path): Path to original ephemeris.
            out_file_path (str or Path): Desired path for converted ephemeris.
            file_format (str): Desired output format. Options are
                'kvn' and 'xml'.
            **save_args: Additional arguments to pass to the save_as method. See
                `save_as` for details.
        """
        cls.open(in_file_path).save_as(
            out_file_path, file_format=file_format, **save_args
        )

    def copy(self) -> "OrbitEphemerisMessage":
        """Create an independent copy of this instance."""
        return OrbitEphemerisMessage(
            self.header.copy(), [segment.copy() for segment in self]
        )

    def steps(self, step_size: float) -> Iterator["components.State"]:
        """Sample Ephemeris at the requested time interval.

        Within each segment, samples are spaced from the useable start time by
        ``step_size``. The useable stop time is always included, so the final
        interval may be shorter when the span is not evenly divisible by
        ``step_size``.

        Args:
            step_size (float): Requested sample interval in seconds.

        Yields:
            State: Sample state.

        Examples:
            Sample states at 60-second intervals:

            >>> for state in oem.steps(60):
            ...     pass

            Note that spacing between segments may also vary. To avoid this
            behavior with multi-segment OEMs, use the segment interface
            directly:

            >>> for segment in oem:
            ...    for state in segment.steps(60):
            ...        pass
        """
        for segment in self:
            for state in segment.steps(step_size):
                yield state

    def resample(
        self, step_size: float, in_place: bool = False
    ) -> "OrbitEphemerisMessage":
        """Resample ephemeris data.

        Replaces the existing ephemeris state data in this OEM with new states
        sampled at the desired sampling interval. The new sampling applies to
        all segments contained in this OEM. Each segment's useable stop time is
        always included, so its final interval may be shorter when its span is
        not evenly divisible by ``step_size``.

        Args:
            step_size (float): Requested sample interval in seconds.
            in_place (bool, optional): Toggle in-place resampling. Default
                is False.

        Returns:
            OrbitEphemerisMessage: Resampled OEM. Returns the original
                instance if in_place is True, or an independent copy otherwise.

        Examples:
            Open an ephemeris file, convert it to a 60-second sampling interval
            and save the result to a new file:

            >>> oem = OrbitEphemerisMessage.open("input.oem")
            >>> oem.resample(60, in_place=True)
            >>> oem.save_as("output.oem")

            To do the same thing without in-place operations:

            >>> oem = OrbitEphemerisMessage.open("input.oem")
            >>> new_oem = oem.resample(60)
            >>> new_oem.save_as("output.oem")
        """
        if in_place:
            for segment in self:
                segment.resample(step_size, in_place=True)
        else:
            oem = self.copy().resample(step_size, in_place=True)
        return oem if not in_place else self

    def save_as(
        self,
        file_path: Union[str, Path],
        file_format: str = "kvn",
        compression: Optional[str] = None,
        epoch_format: str = "iso",
        number_format: str = "scientific",
    ) -> None:
        """Write OEM to file.

        Args:
            file_path (str or Path): Desired path for output ephemeris.
            file_format (str, optional): Type of file to output. Options are
                'kvn' and 'xml'. Default is 'kvn'.
            compression (str, optional): File compression type to use. Options are
                'gzip', 'bz2', and 'lzma'. Default is None.
            epoch_format (str, optional): Format for epoch output. Options are
                'iso'. Default is 'iso'.
            number_format (str, optional): Format for state vector output. Options
                are 'scientific' and 'fixed_cm'. Fixed (cm) representation uses
                centimeter precision. Covariance entries always use scientific
                notation with 14 digits after the decimal point. Note that the
                fixed-point option will produce out-of-spec values (more than 16
                digits) beyond 1e12 km. Default is 'scientific'.
        """
        if epoch_format not in EPOCH_FORMATERS:
            raise ValueError(
                f"Unrecognized epoch format: '{epoch_format}'. "
                f"Options are {list(EPOCH_FORMATERS.keys())}"
            )
        if number_format not in NUMBER_FORMATERS:
            raise ValueError(
                f"Unrecognized number format: '{number_format}'. "
                f"Options are {list(NUMBER_FORMATERS.keys())}"
            )
        if file_format not in ("kvn", "xml"):
            raise ValueError(f"Unrecognized file type: '{file_format}'")
        epoch_formatter = EPOCH_FORMATERS[epoch_format]
        number_formatter = NUMBER_FORMATERS[number_format]

        with _open(file_path, "wb", compression) as output_file:
            if file_format == "kvn":
                output_file.write(
                    bytes(self._to_kvn_oem(epoch_formatter, number_formatter), "utf-8")
                )
            elif file_format == "xml":
                self._to_xml_oem(epoch_formatter, number_formatter).write(
                    output_file,
                    pretty_print=True,
                    encoding="utf-8",
                    xml_declaration=True,
                )

    def _to_kvn_oem(
        self,
        epoch_formatter: Callable[[Time], str],
        number_formatter: Callable[[float], str],
    ) -> str:
        lines = self.header._to_string() + "\n"
        lines += "".join(
            entry._to_string(epoch_formatter, number_formatter)
            for entry in self._segments
        )
        return lines

    def _to_xml_oem(
        self,
        epoch_formatter: Callable[[Time], str],
        number_formatter: Callable[[float], str],
    ) -> ElementTree:
        oem = Element("oem", id="CCSDS_OEM_VERS", version=self.version)
        self.header._to_xml(SubElement(oem, "header"))
        body = SubElement(oem, "body")
        for entry in self._segments:
            entry._to_xml(
                SubElement(body, "segment"), epoch_formatter, number_formatter
            )
        return ElementTree(oem)

    @property
    def states(self) -> List["components.State"]:
        """Return a list of states in all segments."""
        return [state for segment in self for state in segment.states]

    @property
    def covariances(self) -> List["components.Covariance"]:
        """Return a list of covariances in all segments."""
        return [covariance for segment in self for covariance in segment.covariances]

    @property
    def segments(self) -> List["components.EphemerisSegment"]:
        return self._segments

    @property
    def span(self) -> Tuple[Time, Time]:
        return (
            min(segment.useable_start_time for segment in self),
            max(segment.useable_stop_time for segment in self),
        )
