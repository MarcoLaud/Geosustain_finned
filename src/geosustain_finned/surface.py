"""Map wall arc length and inward distance to a fixed elliptical pipe."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from geosustain_finned.geometry import TWO_PI, FinnedSection


class WallSurface:
    """The analytic wall surface of one :class:`~geosustain_finned.geometry.FinnedSection`."""

    def __init__(self, section: FinnedSection) -> None:
        if section.n_fin <= 0:
            raise ValueError("The collar requires a section with fins.")
        if section.fins.corner_radius != 0.0:
            raise NotImplementedError("The fitted collar requires sharp fin corners.")
        self.section = section
        self.curve = section.curve
        self.perimeter = float(self.curve.perimeter)
        self.n_fin = int(section.n_fin)
        self.pitch = self.perimeter / self.n_fin
        self.height = float(section.fins.height)
        self.base_width = float(section.fins.base_width)
        self.top_width = float(section.fins.top_width)
        self.length = float(section.L)
        self.origin = self.perimeter * float(section.phase) / TWO_PI

    @property
    def corner_offsets(self) -> NDArray[np.float64]:
        """The four sharp-corner offsets of a fin, ascending in ``sigma``."""
        half_b, half_t = (0.5 * self.base_width, 0.5 * self.top_width)
        return np.array([-half_b, -half_t, half_t, half_b])

    @property
    def slide_rate(self) -> float:
        """``|dDelta_s/dx|`` -- the arc length the fins travel per unit ``x``."""
        omega = float(self.section.twist_angle)
        if self.section.twist == "straight":
            return 0.0
        if self.section.twist == "continuous":
            return self.perimeter * omega / (TWO_PI * self.length)
        return self.perimeter * 2.0 * omega / (TWO_PI * self.length)

    def delta_s(self, x) -> NDArray[np.float64]:
        """``Delta_s(x) = P_0 theta(x)/2 pi``, vectorised over ``x``."""
        values = np.atleast_1d(np.asarray(x, dtype=float))
        omega = float(self.section.twist_angle)
        if self.section.twist == "straight":
            theta = np.zeros_like(values)
        elif self.section.twist == "continuous":
            theta = omega * values / self.length
        else:
            station = np.mod(values, self.length)
            theta = np.where(
                station < 0.5 * self.length,
                omega * (2.0 * station / self.length),
                omega * (2.0 - 2.0 * station / self.length),
            )
        return self.perimeter * theta / TWO_PI

    def _local(self, sigma) -> NDArray[np.float64]:
        """``sigma`` folded into ``(-p/2, p/2]`` about the nearest fin centre."""
        values = np.atleast_1d(np.asarray(sigma, dtype=float))
        return values - self.pitch * np.round(values / self.pitch)

    def profile(self, sigma) -> NDArray[np.float64]:
        """``H(sigma)``: the repeated sharp trapezoid, zero between the fins."""
        u = np.abs(self._local(sigma))
        half_b, half_t = (0.5 * self.base_width, 0.5 * self.top_width)
        ramp = self.height * (half_b - u) / (half_b - half_t)
        return np.where(u <= half_t, self.height, np.where(u <= half_b, ramp, 0.0))

    def position(self, x, sigma) -> NDArray[np.float64]:
        """``W(x, sigma)``, shape ``(N, 3)``, in the fin-following parametrisation."""
        x_values = np.atleast_1d(np.asarray(x, dtype=float))
        sigma_values = np.atleast_1d(np.asarray(sigma, dtype=float))
        x_values, sigma_values = np.broadcast_arrays(x_values, sigma_values)
        s = sigma_values + self.origin + self.delta_s(x_values)
        point, _, normal = self.curve.frame(s.ravel())
        height = self.profile(sigma_values).ravel()
        planar = point + height[:, None] * normal
        return np.column_stack([x_values.ravel(), planar])
