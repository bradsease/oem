import warnings
from decimal import Decimal, localcontext

import numpy as np
from astropy.time import Time
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Type


def _lagrange_precise(x: np.ndarray, y: np.ndarray, x_eval: float) -> Any:
    """Evaluate a cancellation-prone sample using the original input doubles."""
    with localcontext() as context:
        nodes = [Decimal.from_float(float(value)) for value in x]
        query = Decimal.from_float(float(x_eval))
        separation = min(
            abs(node - other)
            for index, node in enumerate(nodes)
            for other in nodes[:index]
        )
        extent = max(abs(query - node) for node in nodes)
        # Bound the digits lost in products of node-distance ratios, with
        # extra digits for summation and conversion back to double precision.
        context.prec = 32 + len(nodes) * max(0, (extent / separation).adjusted() + 1)
        values = np.array(
            [Decimal.from_float(float(value)) for value in y.flat], dtype=object
        ).reshape(y.shape)
        result = np.zeros(y.shape[1:], dtype=object)
        for index, node in enumerate(nodes):
            basis = Decimal(1)
            for other_index, other in enumerate(nodes):
                if index != other_index:
                    basis *= (query - other) / (node - other)
            result += basis * values[index]
        return np.asarray(result, dtype=float)[()]


def lagrange(x: np.ndarray, y: np.ndarray) -> Callable[[float], Any]:
    """Create a callable Lagrange interpolation polynomial.

    Create a Lagrange interpolation polynomial of order N-1 where N is the
    number of (x, y) coordinates provided.

    Args:
        x (ndarray): Interpolation point x values, length N.
        y (ndarray): Interpolation values, shape (N,) or (N, M).

    Returns:
        callable: Polynomial evaluator called with a scalar x. Returns a
            scalar or M values. Values at sample nodes are returned unchanged.
    """
    # Scale differences, not the nodes, to retain closely spaced sample times.
    scale = np.ptp(x) or 1.0
    differences = (x[:, None] - x) / scale
    np.fill_diagonal(differences, 1.0)
    weights = 1.0 / np.prod(differences, axis=1)

    def evaluate(x_eval: float) -> Any:
        delta = x_eval - x
        matches = np.flatnonzero(delta == 0)
        if matches.size:
            return y[matches[0]].copy()
        terms = weights / delta
        denominator = np.sum(terms)
        # Once cancellation costs three decimal digits, rounded weights can
        # no longer give a near-double-precision result, even for constants.
        if abs(denominator) <= 1e-3 * np.sum(np.abs(terms)):
            return _lagrange_precise(x, y, x_eval)
        return np.dot(terms, y) / denominator

    return evaluate


class HermitePolynomial(object):
    """Hermite interpolating polynomial in Newton divided-difference form."""

    def __init__(self, x: np.ndarray, y: np.ndarray, dy: np.ndarray) -> None:
        count = 2 * x.size
        self._nodes = np.repeat(x, 2)
        table = np.zeros(
            (count, count, *y.shape[1:]), dtype=np.result_type(y, dy, float)
        )
        table[::2, 0] = y
        table[1::2, 0] = y
        table[1::2, 1] = dy

        rows = np.arange(2, count, 2)
        reshape = (-1,) + (1,) * (y.ndim - 1)
        table[rows, 1] = (y[1:] - y[:-1]) / np.diff(x).reshape(reshape)

        for column in range(2, count):
            rows = np.arange(column, count)
            denom = (self._nodes[rows] - self._nodes[rows - column]).reshape(reshape)
            table[rows, column] = (
                table[rows, column - 1] - table[rows - 1, column - 1]
            ) / denom

        diagonal = np.arange(count)
        self._coefficients = table[diagonal, diagonal]

    def __call__(self, x_eval: float) -> Tuple[Any, Any]:
        value = self._coefficients[-1].copy()
        derivative = np.zeros_like(value)

        for idx in range(self._coefficients.shape[0] - 2, -1, -1):
            delta = x_eval - self._nodes[idx]
            derivative = derivative * delta + value
            value = self._coefficients[idx] + value * delta

        return value, derivative


class Interpolator(object):
    _polynomial: Callable[[float], Any]

    @classmethod
    def _samples_required(cls, order: int) -> int:
        raise NotImplementedError

    def __init__(
        self, states: Tuple[Sequence[Any], ...], times: Optional[np.ndarray] = None
    ) -> None:
        self._reference_epoch = states[0][0]
        if times is None:
            times = self._elapsed_times(states)
        # Sample times in seconds from any shared origin; evaluate relative
        # to the first sample to keep the polynomial well conditioned.
        self._time_origin = times[0]
        self._setup(times - self._time_origin, states)

    def __call__(
        self, epoch: Time
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        return self._evaluate((epoch - self.reference_epoch).sec)

    def _evaluate(
        self, t: float
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        raw_state = self._polynomial(t)
        position = raw_state[:3]
        velocity = raw_state[3:6]
        if len(raw_state) == 9:
            acceleration = raw_state[6:]
        else:
            acceleration = None
        return position, velocity, acceleration

    def _elapsed_times(self, states: Tuple[Sequence[Any], ...]) -> np.ndarray:
        reference = self.reference_epoch
        return (Time(states[0]) - reference).sec

    def _setup(self, times: np.ndarray, states: Tuple[Sequence[Any], ...]) -> None:
        raise NotImplementedError

    @property
    def reference_epoch(self) -> Time:
        return self._reference_epoch


class LagrangeStateInterpolator(Interpolator):
    @classmethod
    def _samples_required(cls, order: int) -> int:
        count = order + 1
        if count % 1 != 0:
            raise ValueError("Unachievable order: {order}")
        else:
            return int(count)

    def _setup(self, times: np.ndarray, states: Tuple[Sequence[Any], ...]) -> None:
        state_vectors = np.column_stack(states[1:])
        self._polynomial = lagrange(times, state_vectors)


class HermiteStateInterpolator(Interpolator):
    @classmethod
    def _samples_required(cls, order: int) -> int:
        count = (order + 1) / 2
        if count % 1 != 0:
            raise ValueError("Unachievable order: {order}")
        else:
            return int(count)

    def _setup(self, times: np.ndarray, states: Tuple[Sequence[Any], ...]) -> None:
        state_vectors = np.column_stack(states[1:])
        self._has_accel = state_vectors.shape[1] == 9
        if self._has_accel:
            values = state_vectors[:, :6]
            derivatives = state_vectors[:, 3:]
        else:
            values = state_vectors[:, :3]
            derivatives = state_vectors[:, 3:]
        self._interpolator = HermitePolynomial(times, values, derivatives)

    def _evaluate(
        self, t: float
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        values, derivatives = self._interpolator(t)
        position = values[:3]

        if self._has_accel:
            velocity = values[3:]
            acceleration = derivatives[3:]
        else:
            velocity = derivatives
            acceleration = None

        return position, velocity, acceleration


class EphemerisInterpolator(object):
    method_map: Dict[str, Type[Interpolator]] = {
        "linear": LagrangeStateInterpolator,
        "lagrange": LagrangeStateInterpolator,
        "hermite": HermiteStateInterpolator,
    }

    def __init__(
        self, states: Tuple[Sequence[Any], ...], method: str, order: int
    ) -> None:
        self.base_interpolator = self.method_map[method.lower()]
        self._states = states
        self._order = order
        self._cached_interpolator: Optional[Tuple[int, Interpolator]] = None
        self._populate_interpolator_nodes(states[0], order)

    def __call__(
        self, epoch: Time
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        # Subtract Time objects once per sample; window offsets are precomputed.
        elapsed_time = (epoch - self.reference_epoch).sec
        interpolator = self._get_best_interpolator(epoch, elapsed_time)
        return interpolator._evaluate(elapsed_time - interpolator._time_origin)

    def _populate_interpolator_nodes(self, epochs: Sequence[Time], order: int) -> None:
        samples = self._samples_required(order)
        elapsed_times = (Time(epochs) - self.reference_epoch).sec
        self._elapsed_times = elapsed_times
        self._window_starts = elapsed_times[: len(epochs) - samples + 1]
        self._window_stops = elapsed_times[samples - 1 :]
        self._nodes = np.array(
            [
                np.mean(elapsed_times[idx : (idx + samples)])
                for idx in range(len(elapsed_times) - samples + 1)
            ]
        )

    def _get_best_interpolator(
        self, epoch: Time, elapsed_time: Optional[float] = None
    ) -> Interpolator:
        if elapsed_time is None:
            elapsed_time = (epoch - self.reference_epoch).sec
        # Check Astropy's boundary round-off tolerance only for possible extrapolation.
        if (
            elapsed_time < self._window_starts[0]
            or elapsed_time > self._window_stops[-1]
        ) and not (
            epoch.isclose(self._states[0][0]) or epoch.isclose(self._states[0][-1])
        ):
            warnings.warn(
                f"Extrapolating state at {epoch} outside the state data range "
                f"[{self._states[0][0]}, {self._states[0][-1]}].",
                RuntimeWarning,
                stacklevel=3,
            )
        best_idx = int(np.searchsorted(self._nodes, elapsed_time))
        if best_idx == len(self._nodes):
            best_idx -= 1
        elif best_idx and (
            elapsed_time - self._nodes[best_idx - 1]
            <= self._nodes[best_idx] - elapsed_time
        ):
            best_idx -= 1

        # The nearest mean can lie in a window that does not contain the epoch.
        # Keep single-sample windows unchanged: they cannot bracket an epoch.
        if self._window_starts[best_idx] < self._window_stops[best_idx]:
            if elapsed_time < self._window_starts[best_idx]:
                best_idx = max(
                    0, int(np.searchsorted(self._window_starts, elapsed_time)) - 1
                )
            elif elapsed_time > self._window_stops[best_idx]:
                best_idx = min(
                    len(self._nodes) - 1,
                    int(np.searchsorted(self._window_stops, elapsed_time)),
                )

        cached = self._cached_interpolator
        if cached is None or best_idx != cached[0]:
            samples = self._samples_required(self.order)
            window = slice(best_idx, best_idx + samples)
            interpolator = self.base_interpolator(
                tuple(entry[window] for entry in self._states),
                self._elapsed_times[window],
            )
            self._cached_interpolator = (best_idx, interpolator)
            return interpolator
        return cached[1]

    def _samples_required(self, order: int) -> int:
        """Return the requested window size, limited by available states."""
        return min(
            self.base_interpolator._samples_required(order), len(self._states[0])
        )

    @property
    def reference_epoch(self) -> Time:
        return self._states[0][0]

    @property
    def order(self) -> int:
        return self._order
