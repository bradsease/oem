import re
from enum import Enum
from typing import Any, Dict, List, Set, TextIO, Tuple

from defusedxml.ElementTree import parse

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
                segments.append({"header": {}, "data": [], "cov": []})
                continue
            elif line == "COVARIANCE_START":
                section = Section.COVARIANCE
                continue

            date, *raw_values = line.split()
            if data_length is None:
                data_length = len(raw_values)
                if data_length not in (6, 9):
                    err(idx, "Malformed data entry")
            elif len(raw_values) != data_length:
                err(idx, "Data contains mix of data lengths.")
            try:
                values = tuple(float(entry) for entry in raw_values)
            except Exception:
                err(idx, "Malformed data entry")
            segments[-1]["data"].append((date, *values))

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
                segments.append({"header": {}, "data": [], "cov": []})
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
