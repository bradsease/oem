import re
from array import array
from enum import Enum
from typing import Any, Dict, List, Optional, Set, TextIO, Tuple

import numpy as np
from astropy.time import Time
from defusedxml.ElementTree import parse

from oem.tools import _get_time_scale, _identify_epoch_format, _parse_epoch_batch

Section = Enum("Section", ["HEADER", "META", "DATA", "COVARIANCE"])


HS = r"(?:[ \t]|$)+"
"""Arbitrary Horizontal spacing or EOL"""
KEY_VAL = f"([A-Z_]+){HS}={HS}(.+)"
"""Key-value pair"""

COV_XML_KEYS = (
    "CX_X",
    "CY_X",
    "CY_Y",
    "CZ_X",
    "CZ_Y",
    "CZ_Z",
    "CX_DOT_X",
    "CX_DOT_Y",
    "CX_DOT_Z",
    "CX_DOT_X_DOT",
    "CY_DOT_X",
    "CY_DOT_Y",
    "CY_DOT_Z",
    "CY_DOT_X_DOT",
    "CY_DOT_Y_DOT",
    "CZ_DOT_X",
    "CZ_DOT_Y",
    "CZ_DOT_Z",
    "CZ_DOT_X_DOT",
    "CZ_DOT_Y_DOT",
    "CZ_DOT_Z_DOT",
)


def err(line_number: int, message: str) -> None:
    raise ValueError(f"Error on line {line_number + 2}: {message}")


class _KvnData:
    """Pack a segment's rows as they arrive, bounding temporary epoch storage."""

    def __init__(self, metadata: Dict[str, str]) -> None:
        self.metadata = metadata
        self.values = array("d")
        self.frames: List[str] = []
        self.dates: List[str] = []
        self.batches: List[Time] = []

    def __bool__(self) -> bool:
        return bool(self.values)

    def append(
        self, date: str, values: List[float], frame: Optional[str] = None
    ) -> None:
        self.values.fromlist(values)
        if frame is not None:
            self.frames.append(frame)
        self.dates.append(date)
        if len(self.dates) == 4096:
            self.flush_dates()

    def flush_dates(self) -> None:
        if not self.dates:
            return
        # Use one format and time scale for the entire section, including
        # batches that start with a different spelling of the timestamp.
        if self.batches:
            fmt, scale = self.batches[0].format, self.batches[0].scale
        else:
            fmt = _identify_epoch_format(self.dates[0])
            scale = _get_time_scale(self.metadata)
        try:
            self.batches.append(_parse_epoch_batch(self.dates, fmt, scale))
        except ValueError:
            section = "covariance" if self.frames else "data"
            raise ValueError(f"Malformed {section} section.")
        self.dates.clear()

    def columns(self) -> Tuple[Any, ...]:
        self.flush_dates()
        if len(self.batches) > 1:
            # Passing a list directly makes NumPy unpack every Time scalar.
            batches = np.empty(len(self.batches), dtype=object)
            for index, batch in enumerate(self.batches):
                batches[index] = batch
            self.batches = [Time(batches, precision=6)]
        epochs = self.batches[0]
        # Expose column views of the packed row buffer without copying it.
        values = np.frombuffer(self.values, dtype=np.float64).reshape(len(epochs), -1)
        if self.frames:
            return (epochs, tuple(self.frames), *values.T)
        return (epochs, *values.T)


def parse_kvn_oem(
    ephem_file: TextIO, *, _compact: bool = False
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    section = Section.HEADER
    header: Dict[str, str] = {}
    segments: List[Dict[str, Any]] = []
    covdata = None
    data_length = None

    match = re.match(KEY_VAL, ephem_file.readline())
    if match:
        header[match.group(1)] = match.group(2)
    if "CCSDS_OEM_VERS" not in header:
        err(line_number=0, message='OEM file must start with "CCSDS_OEM_VERS" keyword.')

    for idx, line in enumerate(ephem_file):
        line = line.strip()
        if line == "" or line.startswith("COMMENT"):
            continue  # TODO: Preserve comments

        if line == "META_START" and section is not Section.META:
            if covdata is not None:
                err(idx, "Incomplete covariance")
            if _compact and segments:
                # Don't keep partial batches of strings for every segment.
                segments[-1]["data"].flush_dates()
                segments[-1]["cov"].flush_dates()
            section = Section.META
            metadata: Dict[str, str] = {}
            data: Any = _KvnData(metadata) if _compact else []
            cov: Any = _KvnData(metadata) if _compact else []
            segments.append({"header": metadata, "data": data, "cov": cov})
            continue

        if section is Section.DATA:
            if line == "COVARIANCE_START":
                section = Section.COVARIANCE
                continue

            raw_values = line.split()
            date = raw_values.pop(0)
            if data_length is None:
                data_length = len(raw_values)
                if data_length not in (6, 9):
                    err(idx, "Malformed data entry")
            elif len(raw_values) != data_length:
                err(idx, "Data contains mix of data lengths.")
            try:
                values = list(map(float, raw_values))
            except ValueError:
                err(idx, "Malformed data entry")
            if _compact:
                data.append(date, values)
            else:
                data.append((date, *values))

        elif section is Section.COVARIANCE:
            if line == "COVARIANCE_STOP":
                if covdata is not None:
                    err(idx, "Incomplete covariance")
                continue

            if not covdata:
                covdata = {"frame": metadata["REF_FRAME"]}
                cov_values: List[float] = []
                in_header = True

            if "=" in line:
                if not in_header:
                    err(idx, "Malformed covariance")
                match = re.match(KEY_VAL, line)
                if match:
                    # TODO: Prevent repeats
                    if match.group(1) == "EPOCH":
                        covdata["epoch"] = match.group(2)
                    elif match.group(1) == "COV_REF_FRAME":
                        covdata["frame"] = match.group(2)
                    else:
                        err(idx, "Invalid covariance header")
                else:
                    err(idx, "Invalid covariance header")
            else:
                if in_header:
                    in_header = False
                    cov_data_line = 1
                    cov_values.append(float(line))
                else:
                    cov_data_line += 1
                    raw_values = line.split()
                    if len(raw_values) != cov_data_line:
                        err(idx, "Malformed covariance shape")
                    try:
                        cov_values.extend(map(float, raw_values))
                    except ValueError:
                        err(idx, "Malformed covariance data")

                    if cov_data_line == 6:
                        if _compact:
                            cov.append(covdata["epoch"], cov_values, covdata["frame"])
                        else:
                            cov.append(
                                (covdata["epoch"], covdata["frame"], *cov_values)
                            )
                        covdata = None

        elif section is Section.HEADER:
            match = re.match(KEY_VAL, line)
            if match:
                if match.group(1) in header:
                    err(idx, f"Duplicate header: {match.group(1)}")
                header[match.group(1)] = match.group(2)
            else:
                err(idx, "Invalid header entry")

        elif section is Section.META:
            if line == "META_STOP":
                section = Section.DATA
                data_length = None
                continue

            match = re.match(KEY_VAL, line)
            if match:
                if match.group(1) in metadata:
                    err(idx, f"Duplicate entry: {match.group(1)}")
                metadata[match.group(1)] = match.group(2)
            else:
                err(idx, "Invalid meta entry")

    if covdata is not None:
        err(idx, "Incomplete covariance at end of file")

    return header, segments


def _check_xml_duplicates(section: Any) -> None:
    """Check singleton fields after XML namespace normalization."""
    seen: Set[str] = set()
    for entry in section:
        if entry.tag == "COMMENT":
            continue
        if entry.tag in seen:
            raise ValueError(f"Duplicate field in {section.tag}: {entry.tag}")
        seen.add(entry.tag)


def parse_xml_oem(ephem_file: TextIO) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    parts = parse(ephem_file).getroot()

    for element in parts.iter():
        element.tag = element.tag.rpartition("}")[-1]

    _check_xml_duplicates(parts[0])
    header = {
        entry.tag.rpartition("}")[-1]: entry.text
        for entry in parts[0]
        if entry.tag.rpartition("}")[-1] != "COMMENT"
    }
    header["CCSDS_OEM_VERS"] = parts.attrib["version"]

    segments: List[Dict[str, Any]] = []
    for raw_segment in parts[1]:
        raw_metadata, raw_data = raw_segment

        _check_xml_duplicates(raw_metadata)
        for entry in raw_data:
            if entry.tag in ("stateVector", "covarianceMatrix"):
                _check_xml_duplicates(entry)

        segment: Dict[str, Any] = {}
        segment["header"] = {
            entry.tag.rpartition("}")[-1]: entry.text
            for entry in raw_metadata
            if entry.tag.rpartition("}")[-1] != "COMMENT"
        }

        keys: Tuple[str, ...] = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
        acceleration_keys = ("X_DDOT", "Y_DDOT", "Z_DDOT")
        acceleration_counts = {
            sum(entry.find(key) is not None for key in acceleration_keys)
            for entry in raw_data
            if entry.tag == "stateVector"
        }
        if acceleration_counts not in ({0}, {3}):
            raise ValueError(
                "Malformed data section: incomplete or inconsistent acceleration vectors"
            )
        if acceleration_counts == {3}:
            keys += acceleration_keys
        try:
            segment["data"] = tuple(
                (entry.find("EPOCH").text,)
                + tuple(float(entry.find(key).text) for key in keys)
                for entry in raw_data
                if entry.tag.rpartition("}")[-1] == "stateVector"
            )
        except Exception:
            raise ValueError("Malformed data section")

        ref_frame = raw_metadata.find("REF_FRAME")

        def cov_ref_frame(entry: Any) -> str:
            entry_ref_frame = entry.find("COV_REF_FRAME")
            return (entry_ref_frame if entry_ref_frame is not None else ref_frame).text

        try:
            segment["cov"] = tuple(
                (
                    entry.find("EPOCH").text,
                    cov_ref_frame(entry),
                    *(float(entry.find(key).text) for key in COV_XML_KEYS),
                )
                for entry in raw_data
                if entry.tag.rpartition("}")[-1] == "covarianceMatrix"
            )
        except Exception:
            raise ValueError("Malformed covariance section")

        segments.append(segment)

    return header, segments
