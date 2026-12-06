from pathlib import Path

import numpy as np
import pytest

from oem import OrbitEphemerisMessage
from oem.components import Covariance


def test_segment_copy(benchmark, real_oem):
    benchmark(real_oem.segments[0].copy)


def test_message_copy(benchmark, real_oem):
    benchmark(real_oem.copy)


def test_resample_copy(benchmark, real_oem):
    """Include copy costs in non-in-place resampling at a lower cadence."""
    benchmark(real_oem.resample, 120)


def test_message_copy_with_covariance(benchmark):
    path = Path(__file__).parents[1] / "tests/samples/v2_0/valid/sample02.oem"
    oem = OrbitEphemerisMessage.open(path)
    assert oem.covariances

    benchmark(oem.copy)


@pytest.mark.parametrize("covariance_count", (2, 1000))
def test_resample_padded_with_covariance(benchmark, covariance_count):
    """Include covariance copying and total-bound updates in resampling."""
    path = Path(__file__).parents[1] / "tests/samples/real/LEO_60s.oem"
    source = OrbitEphemerisMessage.open(path)
    states = source.states
    endpoints = (states[0].epoch, states[-1].epoch)
    oem = OrbitEphemerisMessage.from_states(
        states,
        covariances=[
            Covariance(endpoints[index % 2], "ICRF", np.eye(6))
            for index in range(covariance_count)
        ],
        object_name="TEST",
        object_id="TEST",
        originator="TEST",
        useable_start_time=states[1].epoch,
        useable_stop_time=states[-2].epoch,
    )

    benchmark(oem.resample, 120)
