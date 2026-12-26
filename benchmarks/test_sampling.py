from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage
from oem.components import State


def test_initial_sample(benchmark, real_oem_path):
    """Measure parsing plus first interpolation, including interpolator setup."""

    def sample():
        oem = OrbitEphemerisMessage.open(real_oem_path)
        start, stop = oem.span
        return oem(start + (stop - start) / 2)

    benchmark(sample)


def test_cached_interpolation(benchmark, real_oem):
    """Measure repeated samples that reuse the current local interpolator."""
    epoch = real_oem.span[0] + TimeDelta(1, format="sec")
    real_oem(epoch)

    benchmark(real_oem, epoch)


def test_cached_irregular_interpolation(benchmark):
    """Measure repeated sampling in a cancellation-prone degree-five window."""
    start = Time("2025-01-01T00:00:00", scale="utc", precision=6)
    oem = OrbitEphemerisMessage.from_states(
        [
            State(
                start + TimeDelta(seconds, format="sec"),
                "EME2000",
                "EARTH",
                [7000, 7.5 * seconds, 0],
                [0, 7.5, 0],
            )
            for seconds in (0, 3600, 3601, 3602, 3603, 3604)
        ],
        object_name="TEST",
        object_id="2025-001A",
        originator="TEST",
    )
    epoch = start + TimeDelta(900, format="sec")
    oem(epoch)

    benchmark(oem, epoch)


def test_interpolation_across_windows(benchmark, real_oem):
    """Measure a full source cadence scan, including local-window replacement."""
    epochs = tuple(state.epoch for state in real_oem.states)

    def sample_all():
        return tuple(real_oem(epoch) for epoch in epochs)

    benchmark(sample_all)
