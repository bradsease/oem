"""Compare strict linear, tolerant linear, and tolerant binary lookups."""

import pytest
from astropy.time import Time, TimeDelta

from oem import OrbitEphemerisMessage, compare, tools
from oem.components import State, segment


def _strict_contains(span, epoch):
    return epoch >= span[0] and epoch <= span[1]


def _linear_sample(self, epoch):
    for segment in self:
        if epoch in segment:
            return segment(epoch)
    raise ValueError(f"Epoch {epoch} not contained")


def _linear_contains(self, epoch):
    return any(epoch in segment for segment in self._segments)


@pytest.fixture(params=("strict", "tolerant", "binary"))
def span_check(request, monkeypatch, benchmark):
    check = _strict_contains if request.param == "strict" else tools.epoch_span_contains
    monkeypatch.setattr(segment, "epoch_span_contains", check)
    monkeypatch.setattr(compare, "epoch_span_contains", check)
    if request.param != "binary":
        for cls in (OrbitEphemerisMessage, compare.EphemerisCompare):
            monkeypatch.setattr(cls, "__call__", _linear_sample)
            monkeypatch.setattr(cls, "__contains__", _linear_contains)
    benchmark.extra_info["span_check"] = request.param
    return check


@pytest.mark.parametrize("position", ("inside", "start", "stop", "before", "after"))
def test_span_membership(benchmark, span_check, position):
    start, stop = Time(("2026-06-01T00:00:00", "2026-06-01T00:05:00"), scale="utc")
    epoch = {
        "inside": start + TimeDelta(150, format="sec"),
        "start": start,
        "stop": stop,
        "before": start - TimeDelta(1, format="sec"),
        "after": stop + TimeDelta(1, format="sec"),
    }[position]
    result = benchmark(span_check, (start, stop), epoch)
    assert bool(result) == (position in ("inside", "start", "stop"))


def test_computed_stop_membership(benchmark, span_check):
    start = Time("2026-06-01T00:00:00", scale="utc")
    stop = Time("2026-06-01T00:05:00", scale="utc")
    epoch = start + TimeDelta(300, format="sec")
    assert epoch.isclose(stop)
    result = benchmark(span_check, (start, stop), epoch)
    expected = epoch <= stop if span_check is _strict_contains else True
    assert bool(result) == bool(expected)


@pytest.fixture(scope="module", params=(1, 4, 16, 50), ids=lambda n: f"segments={n}")
def multisegment_oem(request):
    start = Time("2026-06-01T00:00:00", scale="utc")
    segments = []
    for index in range(request.param):
        states = [
            State(
                start + TimeDelta(seconds, format="sec"),
                "EME2000",
                "EARTH",
                [7000, 7 * seconds, 0],
                [0, 7, 0],
            )
            for seconds in (120 * index, 120 * index + 60)
        ]
        message = OrbitEphemerisMessage.from_states(
            states,
            object_name="TEST",
            object_id="2026-001A",
            originator="TEST",
            interpolation="LINEAR",
            interpolation_degree=1,
        )
        segments.extend(message.segments)
    return OrbitEphemerisMessage.from_segments(segments, originator="TEST")


@pytest.mark.parametrize("position", ("first", "last", "gap", "after"))
def test_message_membership(benchmark, span_check, multisegment_oem, position):
    segments = multisegment_oem.segments
    selected = segments[0] if position == "first" else segments[-1]
    start, stop = selected.span
    if position == "gap":
        epoch = segments[0].span[1] + TimeDelta(30, format="sec")
    elif position == "after":
        epoch = stop + TimeDelta(30, format="sec")
    else:
        epoch = start + (stop - start) / 2
    result = benchmark(lambda: epoch in multisegment_oem)
    assert bool(result) == (position in ("first", "last"))


@pytest.mark.parametrize("position", ("first", "last"))
def test_message_sample(benchmark, span_check, multisegment_oem, position):
    selected = multisegment_oem.segments[0 if position == "first" else -1]
    start, stop = selected.span
    epoch = start + (stop - start) / 2
    multisegment_oem(epoch)
    result = benchmark(multisegment_oem, epoch)
    assert result.epoch == epoch


def test_message_steps(benchmark, span_check, multisegment_oem):
    tuple(multisegment_oem.steps(30))
    result = benchmark(lambda: tuple(multisegment_oem.steps(30)))
    assert len(result) == 3 * len(multisegment_oem.segments)


@pytest.fixture(scope="module")
def multisegment_comparison(multisegment_oem):
    return multisegment_oem - multisegment_oem


def test_comparison_sample(benchmark, span_check, multisegment_comparison):
    start, stop = multisegment_comparison.segments[-1].span
    epoch = start + (stop - start) / 2
    multisegment_comparison(epoch)
    result = benchmark(multisegment_comparison, epoch)
    assert result.range == 0


def test_real_cached_sample(benchmark, span_check, real_oem):
    epoch = real_oem.span[0] + TimeDelta(1, format="sec")
    real_oem(epoch)
    result = benchmark(real_oem, epoch)
    assert result.epoch == epoch
