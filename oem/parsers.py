import re
from array import array
from enum import Enum
from typing import Any, Dict, Iterator, List, Set, TextIO, Tuple

import numpy as np
from astropy.time import Time
from defusedxml.ElementTree import iterparse

from oem.tools import _bulk_parse_epochs

Section = Enum("Section", ["HEADER", "META", "DATA", "COVARIANCE"])


KEY_VAL = r"([A-Z_]+)[ \t]*=[ \t]*(.+)"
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
    raise ValueError(f"Error on line {line_number}: {message}")


class _PackedRows:
    """Collect numeric rows in one buffer and parse timestamps in batches."""

    def __init__(self, metadata: Dict[str, str], section: str) -> None:
        self.metadata, self.section = metadata, section
        self.values = array("d")
        self.frames: List[str] = []
        self.dates: List[str] = []
        self.batches: List[Time] = []

    def __bool__(self) -> bool:
        return bool(self.values)

    def append(self, row: Tuple[Any, ...]) -> None:
        """Accept a completed covariance row."""
        date, frame, *values = row
        self.frames.append(frame)
        self.add_vector(date, values)

    def add_vector(self, date: str, values: List[float]) -> None:
        self.values.fromlist(values)
        self.dates.append(date)
        if len(self.dates) == 4096:
            self.flush()

    def flush(self) -> None:
        if self.dates:
            try:
                batch = _bulk_parse_epochs(self.dates, self.metadata)
                if self.batches and batch.format != self.batches[0].format:
                    raise ValueError("Mixed epoch formats")
            except ValueError:
                raise ValueError(f"Malformed {self.section} section.")
            self.batches.append(batch)
            self.dates.clear()

    def columns(self) -> Tuple[Any, ...]:
        self.flush()
        if len(self.batches) > 1:
            # A plain list makes NumPy unpack every Time scalar.
            batches = np.empty(len(self.batches), dtype=object)
            for i, batch in enumerate(self.batches):
                batches[i] = batch
            self.batches = [Time(batches, precision=6)]
        epochs = self.batches[0]
        columns = np.frombuffer(self.values).reshape(len(epochs), -1).T
        if self.frames:
            return (epochs, self.frames, *columns)
        return (epochs, *columns)


def parse_kvn_oem(
    ephem_file: TextIO,
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    section = Section.HEADER
    header: Dict[str, str] = {}
    segments: List[Dict[str, Any]] = []
    covdata = None
    data_length = None

    lines = enumerate(ephem_file, start=1)
    first_number, first_line = next(
        ((number, line) for number, line in lines if line.strip()), (1, "")
    )
    match = re.match(KEY_VAL, first_line.strip())
    if match:
        header[match.group(1)] = match.group(2)
    if "CCSDS_OEM_VERS" not in header:
        err(first_number, 'OEM file must start with "CCSDS_OEM_VERS" keyword.')

    for idx, line in lines:
        line = line.strip()
        if line == "" or line.startswith("COMMENT"):
            continue  # TODO: Preserve comments

        elif section == Section.DATA:
            if line == "META_START":
                section = Section.META
                segments.append({"header": {}})
                continue
            elif line == "COVARIANCE_START":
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
                values = [float(entry) for entry in raw_values]
            except ValueError:
                err(idx, "Malformed data entry")
            segments[-1]["data"].add_vector(date, values)

        elif section == Section.COVARIANCE:
            if line == "COVARIANCE_STOP":
                if covdata is not None:
                    err(idx, "Incomplete covariance")
                section = Section.DATA
                continue
            elif line == "META_START":
                if covdata is not None:
                    err(idx, "Incomplete covariance")
                err(idx, "Missing COVARIANCE_STOP before META_START")

            if not covdata:
                covdata = {
                    "frame": segments[-1]["header"]["REF_FRAME"],
                    "data": (),
                }
                cov_headers: Set[str] = set()
                in_header = True

            if "=" in line:
                if not in_header:
                    err(idx, "Malformed covariance")
                match = re.match(KEY_VAL, line)
                if match:
                    if match.group(1) in cov_headers:
                        err(idx, f"Duplicate covariance header: {match.group(1)}")
                    cov_headers.add(match.group(1))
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
                    covdata["data"] = covdata["data"] + (float(line),)
                else:
                    cov_data_line += 1
                    raw_values = line.split()
                    if len(raw_values) != cov_data_line:
                        err(idx, "Malformed covariance shape")
                    try:
                        covdata["data"] = covdata["data"] + tuple(
                            float(entry) for entry in raw_values
                        )
                    except ValueError:
                        err(idx, "Malformed covariance data")

                    if cov_data_line == 6:
                        segments[-1]["cov"].append(
                            (
                                covdata["epoch"],
                                covdata["frame"],
                                *covdata["data"],
                            )
                        )
                        covdata = None

        elif section == Section.HEADER:
            if line == "META_START":
                section = Section.META
                segments.append({"header": {}})
                continue

            match = re.match(KEY_VAL, line)
            if match:
                if match.group(1) in header:
                    err(idx, f"Duplicate header: {match.group(1)}")
                header[match.group(1)] = match.group(2)
            else:
                err(idx, "Invalid header entry")

        elif section == Section.META:
            if line == "META_STOP":
                section = Section.DATA
                data_length = None
                if len(segments) > 1:
                    segments[-2]["data"].flush()
                    segments[-2]["cov"].flush()
                segment = segments[-1]
                segment["data"] = _PackedRows(segment["header"], "data")
                segment["cov"] = _PackedRows(segment["header"], "covariance")
                continue

            match = re.match(KEY_VAL, line)
            if match:
                if match.group(1) in segments[-1]["header"]:
                    err(idx, f"Duplicate entry: {match.group(1)}")
                segments[-1]["header"][match.group(1)] = match.group(2)
            else:
                err(idx, "Invalid meta entry")

    if covdata is not None:
        err(idx, "Incomplete covariance at end of file")
    if section == Section.COVARIANCE:
        err(idx, "Missing COVARIANCE_STOP at end of file")

    return header, segments


def _xml_fields(section: Any) -> Dict[str, str]:
    """Collect singleton fields after XML namespace normalization."""
    fields = {}
    for entry in section:
        key = entry.tag.rpartition("}")[-1]
        if key == "COMMENT":
            continue
        if key in fields:
            tag = section.tag.rpartition("}")[-1]
            raise ValueError(f"Duplicate field in {tag}: {key}")
        fields[key] = entry.text
    return fields


def _parse_xml_data(
    events: Iterator[Tuple[str, Any]],
    parent: Any,
    metadata: Dict[str, str],
    compact: bool,
) -> Dict[str, Any]:
    data: Any = _PackedRows(metadata, "data") if compact else []
    cov: Any = _PackedRows(metadata, "covariance") if compact else []
    keys: Tuple[str, ...] = ("X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT")
    acceleration_keys = ("X_DDOT", "Y_DDOT", "Z_DDOT")

    depth = 0
    for event, entry in events:
        if event == "start":
            depth += 1
            continue
        if entry is parent:
            break
        depth -= 1
        if depth:
            continue
        # Clearing a record alone leaves an empty element per row in the tree.
        parent.remove(entry)
        tag = entry.tag.rpartition("}")[-1]
        if tag not in ("stateVector", "covarianceMatrix"):
            continue
        fields = _xml_fields(entry)
        date = fields.get("EPOCH")
        if not date:
            section = "data" if tag == "stateVector" else "covariance"
            raise ValueError(f"Malformed {section} section")
        if tag == "stateVector":
            count = len(fields.keys() & acceleration_keys)
            if not data and count == 3:
                keys += acceleration_keys
            if len(keys) != 6 + count:
                raise ValueError(
                    "Malformed data section: incomplete or inconsistent acceleration vectors"
                )
            try:
                values = [float(fields[key]) for key in keys]
            except (KeyError, TypeError, ValueError):
                raise ValueError("Malformed data section")
            if compact:
                data.add_vector(date, values)
            else:
                data.append((date, *values))
        else:
            frame = fields.get("COV_REF_FRAME", metadata.get("REF_FRAME"))
            try:
                cov.append((date, frame, *(float(fields[key]) for key in COV_XML_KEYS)))
            except (KeyError, TypeError, ValueError):
                raise ValueError("Malformed covariance section")

    if not data:
        raise ValueError("Malformed data section")
    if compact:
        data.flush()
        cov.flush()
    else:
        data, cov = tuple(data), tuple(cov)
    return {"header": metadata, "data": data, "cov": cov}


def parse_xml_oem(
    ephem_file: TextIO, *, _compact: bool = False
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    segments = []
    metadata = None
    events = iterparse(ephem_file, events=("start", "end"))
    for event, entry in events:
        tag = entry.tag.rpartition("}")[-1]
        if event == "end" and tag == "metadata":
            metadata = _xml_fields(entry)
        elif event == "start" and tag == "data":
            if metadata is None:
                raise ValueError("Missing segment metadata")
            segments.append(_parse_xml_data(events, entry, metadata, _compact))
            metadata = None
        elif event == "end" and tag == "segment":
            children = [child.tag.rpartition("}")[-1] for child in entry]
            if children != ["metadata", "data"]:
                raise ValueError("Malformed segment")

    header = _xml_fields(events.root[0])
    header["CCSDS_OEM_VERS"] = events.root.attrib["version"]
    return header, segments
