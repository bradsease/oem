import numpy as np
import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import EphemerisSegment, MetaDataSection


@pytest.fixture(params=(10, 1_000, 10_000))
def segment(request):
    """Build ordered data outside the measured constructor call."""
    count = request.param
    epochs = tuple(
        Time("2025-01-01T00:00:00", scale="utc", precision=6)
        + TimeDelta(np.arange(count), format="sec")
    )
    metadata = MetaDataSection(
        {
            "OBJECT_NAME": "TEST",
            "OBJECT_ID": "2025-001A",
            "CENTER_NAME": "EARTH",
            "REF_FRAME": "EME2000",
            "TIME_SYSTEM": "UTC",
            "START_TIME": epochs[0].isot,
            "STOP_TIME": epochs[-1].isot,
        }
    )
    zero = (0.0,) * count
    return EphemerisSegment(
        metadata,
        (epochs, (7000.0,) * count, zero, zero, zero, (7.5,) * count, zero),
    )


def test_from_segments(benchmark, segment):
    """Measure the complete constructor, including epoch validation."""
    benchmark(OrbitEphemerisMessage.from_segments, [segment], originator="TEST")


def test_from_states(benchmark, segment):
    """Create State objects before measuring the complete constructor."""
    states = tuple(segment.states)
    benchmark(
        OrbitEphemerisMessage.from_states,
        states,
        object_name="TEST",
        object_id="2025-001A",
        originator="TEST",
    )
