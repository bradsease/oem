# Interacting with Files

[Back to documentation index](index.md) | [Working with Data](data.md)

The `OrbitEphemerisMessage` class is the primary interface for OEM files, regardless of the internal file format, KVN (Key-Value Notation, the most common) or XML. To open an OEM into the current context, use the `.open` class method.

```python
from oem import OrbitEphemerisMessage

ephemeris = OrbitEphemerisMessage.open("input_file.oem")
```

In KVN files, the first nonblank line must contain the `CCSDS_OEM_VERS` assignment. You can indent this line and omit spaces on either side of `=` in assignments.

The `OrbitEphemerisMessage` facilitates writing of OEMs. To save an already-open OEM, use `.save_as` and optionally specify the internal data format. The default internal data format is `kvn`.

```python
ephemeris.save_as("output.oem", file_format="xml")
```

The `number_format` option controls the state vector values, including optional
acceleration. The default is `"scientific"`. Use `"fixed_cm"` for fixed-point state
values with six decimal places. Covariance entries always use scientific notation
with 14 digits after the decimal point in both KVN and XML files. This keeps small
variance and covariance values from being rounded to zero by `"fixed_cm"`.

To convert an ephemeris directly from one format to another, use the `.convert` class method. For example, to convert an XML-formatted OEM to KVN format:

```python
OrbitEphemerisMessage.convert("input_file.oem", "output_file.oem", "kvn")
```

Ephemeris files compressed with gzip, bz2, and lzma are also natively supported for reading and writing. To write compressed output, pass the `compression` option to `.save_as` or `.convert`; `convert` forwards this option to the save operation.

```python
ephemeris = OrbitEphemerisMessage.open("input_file.oem.gz")
ephemeris.save_as("new_file.oem.bz2", compression="bz2")

OrbitEphemerisMessage.convert(
    "input_file.oem", "output.xml.gz", "xml", compression="gzip"
)
```
