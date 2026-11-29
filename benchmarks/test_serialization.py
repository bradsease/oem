from pathlib import Path

import pytest

from oem import OrbitEphemerisMessage


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
def test_save_as(benchmark, real_oem, tmp_path, file_format):
    """Measure serialization and write I/O for each supported OEM format."""
    output_path = tmp_path / "output.oem"
    benchmark(real_oem.save_as, output_path, file_format=file_format)


@pytest.mark.parametrize("file_format", ("kvn", "xml"))
@pytest.mark.parametrize("number_format", ("scientific", "fixed_cm"))
def test_save_as_with_covariance(benchmark, tmp_path, file_format, number_format):
    """Measure both number formats with state and covariance data."""
    source = (
        Path(__file__).parents[1]
        / "tests"
        / "samples"
        / "v2_0"
        / "valid"
        / "sample02.oem"
    )
    oem = OrbitEphemerisMessage.open(source)
    benchmark(
        oem.save_as,
        tmp_path / "covariance.oem",
        file_format=file_format,
        number_format=number_format,
    )
