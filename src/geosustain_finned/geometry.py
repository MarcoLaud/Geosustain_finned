"""Smooth base curves, wall-normal fin profiles and helical fin paths."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import cumulative_simpson

TWO_PI = 2.0 * np.pi

BASES: tuple[str, ...] = ("circle", "ellipse", "egg")

TWISTS: tuple[str, ...] = ("straight", "continuous", "alternating")

_N_SAMPLES = 200001

_GAUSS_ORDER = 12

BASE_WIDTH_RATIO = 2.0

TOP_WIDTH_RATIO = 0.7

MAX_TWIST_ANGLE = 4.0 * TWO_PI


def _parametrisation(
    base: str, a: float, b: float, asymmetry: float, t: NDArray[np.float64]
) -> tuple[NDArray[np.float64], ...]:
    """Return ``y, z, y', z', y'', z''`` of the parametrisation at parameter ``t``."""
    cos_t, sin_t = (np.cos(t), np.sin(t))
    if base == "circle":
        return (a * cos_t, a * sin_t, -a * sin_t, a * cos_t, -a * cos_t, -a * sin_t)
    if base == "ellipse":
        return (a * cos_t, b * sin_t, -a * sin_t, b * cos_t, -a * cos_t, -b * sin_t)
    if base == "egg":
        return (
            a * cos_t,
            b * (sin_t + 0.5 * asymmetry * np.sin(2.0 * t)),
            -a * sin_t,
            b * (cos_t + asymmetry * np.cos(2.0 * t)),
            -a * cos_t,
            b * (-sin_t - 2.0 * asymmetry * np.sin(2.0 * t)),
        )
    raise ValueError(f"unknown base curve {base!r}; choose from {BASES}")


def _area_and_perimeter(
    base: str, a: float, b: float, asymmetry: float
) -> tuple[float, float]:
    """Area and perimeter of the closed curve by the periodic trapezoid rule."""
    t = np.linspace(0.0, TWO_PI, _N_SAMPLES)
    y, z, dy, dz, _, _ = _parametrisation(base, a, b, asymmetry, t)
    speed = np.hypot(dy, dz)
    perimeter = float(np.mean(speed[:-1]) * TWO_PI)
    area = float(0.5 * np.mean((y * dz - z * dy)[:-1]) * TWO_PI)
    return (area, perimeter)


@dataclass(frozen=True)
class _ArcTable:
    """Sampled arc-length map ``s(t)`` of one curve, plus its integral quantities."""

    t: NDArray[np.float64]
    s: NDArray[np.float64]
    area: float
    perimeter: float


@lru_cache(maxsize=32)
def _arc_table(base: str, a: float, b: float, asymmetry: float) -> _ArcTable:
    """Build (and memoise) the arc-length table of a curve."""
    area, perimeter = _area_and_perimeter(base, a, b, asymmetry)
    t = np.linspace(0.0, TWO_PI, _N_SAMPLES)
    _, _, dy, dz, _, _ = _parametrisation(base, a, b, asymmetry, t)
    speed = np.hypot(dy, dz)
    arc = np.concatenate(([0.0], cumulative_simpson(speed, x=t)))
    arc *= perimeter / arc[-1]
    t.setflags(write=False)
    arc.setflags(write=False)
    return _ArcTable(t=t, s=arc, area=area, perimeter=perimeter)


@lru_cache(maxsize=32)
def _scale_to_unit_hydraulic_diameter(
    base: str, aspect_ratio: float, asymmetry: float
) -> float:
    """Scale factor that turns the ``a = 1`` curve into one with ``D_h = 1``."""
    area, perimeter = _area_and_perimeter(base, 1.0, 1.0 / aspect_ratio, asymmetry)
    return perimeter / (4.0 * area)


class BaseCurve:
    """A smooth base curve parametrised by arc length and scaled to ``D_h = 1``."""

    def __init__(
        self, base: str, aspect_ratio: float = 1.0, asymmetry: float = 0.0
    ) -> None:
        if base not in BASES:
            raise ValueError(f"unknown base curve {base!r}; choose from {BASES}")
        aspect_ratio = float(aspect_ratio)
        asymmetry = float(asymmetry)
        if not np.isfinite(aspect_ratio) or aspect_ratio <= 0.0:
            raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio!r}")
        if base == "circle" and aspect_ratio != 1.0:
            raise ValueError(
                "the circle has aspect_ratio 1.0; use `ellipse` for AR != 1"
            )
        if base != "egg" and asymmetry != 0.0:
            raise ValueError(f"asymmetry is an `egg` parameter only, got base {base!r}")
        if not 0.0 <= asymmetry <= 0.3:
            raise ValueError(f"Egg asymmetry must lie in [0, 0.3], got {asymmetry!r}")
        self.base = base
        self.aspect_ratio = aspect_ratio
        self.asymmetry = asymmetry
        scale = _scale_to_unit_hydraulic_diameter(base, aspect_ratio, asymmetry)
        self.a = scale
        self.b = scale / aspect_ratio
        table = _arc_table(base, self.a, self.b, asymmetry)
        self._table = table
        self.area = table.area
        self.perimeter = table.perimeter
        self.hydraulic_diameter = 4.0 * table.area / table.perimeter

    def __repr__(self) -> str:
        return f"BaseCurve(base={self.base!r}, aspect_ratio={self.aspect_ratio!r}, asymmetry={self.asymmetry!r})"

    def _speed(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        """``|dP/dt|`` of the parametrisation."""
        _, _, dy, dz, _, _ = _parametrisation(
            self.base, self.a, self.b, self.asymmetry, t
        )
        return np.hypot(dy, dz)

    def _t_of_s(self, s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Invert the arc-length map to round-off."""
        table = self._table
        s = np.mod(s, self.perimeter)
        index = np.clip(np.searchsorted(table.s, s) - 1, 0, _N_SAMPLES - 2)
        t_node = table.t[index]
        s_node = table.s[index]
        t = t_node + (s - s_node) / self._speed(t_node)
        for _ in range(2):
            step = t - t_node
            arc = s_node + step / 6.0 * (
                self._speed(t_node)
                + 4.0 * self._speed(t_node + 0.5 * step)
                + self._speed(t)
            )
            t = t - (arc - s) / self._speed(t)
        return t

    def frame(
        self, s
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Position, unit tangent and unit inward normal at arc length ``s``, shape ``(k, 2)``."""
        t = self._t_of_s(np.atleast_1d(np.asarray(s, dtype=float)))
        y, z, dy, dz, _, _ = _parametrisation(
            self.base, self.a, self.b, self.asymmetry, t
        )
        speed = np.hypot(dy, dz)
        tangent = np.column_stack([dy / speed, dz / speed])
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        return (np.column_stack([y, z]), tangent, normal)

    @staticmethod
    def _shaped(values: NDArray[np.float64], s) -> NDArray[np.float64]:
        """Drop the leading axis again when ``s`` was a scalar."""
        return values[0] if np.ndim(s) == 0 else values

    def point(self, s) -> NDArray[np.float64]:
        return self._shaped(self.frame(s)[0], s)

    def tangent(self, s) -> NDArray[np.float64]:
        """Unit tangent at arc length ``s``, pointing in the direction of increasing ``s``."""
        return self._shaped(self.frame(s)[1], s)

    def normal(self, s) -> NDArray[np.float64]:
        return self._shaped(self.frame(s)[2], s)

    def curvature(self, s) -> NDArray[np.float64]:
        """Signed curvature at ``s``; positive for a convex curve traversed counter-clockwise."""
        t = self._t_of_s(np.atleast_1d(np.asarray(s, dtype=float)))
        _, _, dy, dz, ddy, ddz = _parametrisation(
            self.base, self.a, self.b, self.asymmetry, t
        )
        kappa = (dy * ddz - dz * ddy) / np.hypot(dy, dz) ** 3
        return self._shaped(kappa, s)

    def wall_point(self, s, n) -> NDArray[np.float64]:
        """Map wall coordinates to the cross-section: ``Phi(s, n) = P(s) + n N(s)``."""
        s_arr = np.atleast_1d(np.asarray(s, dtype=float))
        n_arr = np.atleast_1d(np.asarray(n, dtype=float))
        position, _, normal = self.frame(s_arr)
        points = position + n_arr[:, None] * normal
        return points[0] if np.ndim(s) == 0 and np.ndim(n) == 0 else points


def make_base_curve(
    base: str, aspect_ratio: float = 1.0, asymmetry: float = 0.0
) -> BaseCurve:
    return BaseCurve(base, aspect_ratio=aspect_ratio, asymmetry=asymmetry)


@dataclass(frozen=True)
class FinProfile:
    """The isosceles fin trapezoid in wall coordinates ``(s, n)``."""

    height: float
    base_width: float | None = None
    top_width: float | None = None
    corner_radius: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "height", float(self.height))
        if self.base_width is None:
            object.__setattr__(self, "base_width", BASE_WIDTH_RATIO * self.height)
        else:
            object.__setattr__(self, "base_width", float(self.base_width))
        if self.top_width is None:
            object.__setattr__(self, "top_width", TOP_WIDTH_RATIO * self.height)
        else:
            object.__setattr__(self, "top_width", float(self.top_width))
        object.__setattr__(self, "corner_radius", float(self.corner_radius))
        if self.height <= 0.0:
            raise ValueError(f"fin height must be positive, got {self.height!r}")
        if not 0.0 < self.top_width <= self.base_width:
            raise ValueError(
                f"Fin widths require 0 < w_t <= w_b, got w_t={self.top_width!r}, w_b={self.base_width!r}"
            )
        if self.corner_radius < 0.0:
            raise ValueError(f"corner_radius must be >= 0, got {self.corner_radius!r}")

    @classmethod
    def from_ratios(
        cls,
        height: float,
        base_ratio: float = BASE_WIDTH_RATIO,
        top_ratio: float = TOP_WIDTH_RATIO,
        corner_radius: float = 0.0,
    ) -> FinProfile:
        """Build the trapezoid from its height and width ratios."""
        return cls(
            height=height,
            base_width=base_ratio * height,
            top_width=top_ratio * height,
            corner_radius=corner_radius,
        )

    @property
    def slant(self) -> float:
        """Length of one sloping side of the trapezoid in wall coordinates."""
        return float(np.hypot(self.height, 0.5 * (self.base_width - self.top_width)))

    @property
    def area(self) -> float:
        """Planar area of the trapezoid, ``h (w_b + w_t)/2`` (the ``kappa = 0`` limit)."""
        return 0.5 * self.height * (self.base_width + self.top_width)


@dataclass(frozen=True)
class _Piece:
    """One analytic piece of a fin outline in wall coordinates ``(s, n)``."""

    start: tuple[float, float]
    end: tuple[float, float]
    centre: tuple[float, float] | None = None
    radius: float = 0.0
    angle0: float = 0.0
    sweep: float = 0.0

    @property
    def length(self) -> float:
        """Length of the piece in the ``(s, n)`` plane."""
        if self.centre is None:
            return float(
                np.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])
            )
        return float(abs(self.sweep) * self.radius)

    def evaluate(self, tau: NDArray[np.float64]) -> tuple[NDArray[np.float64], ...]:
        """Return ``s, n, ds/dtau, dn/dtau`` at parameters ``tau`` in ``[0, 1]``."""
        if self.centre is None:
            d_s = self.end[0] - self.start[0]
            d_n = self.end[1] - self.start[1]
            return (
                self.start[0] + tau * d_s,
                self.start[1] + tau * d_n,
                np.full_like(tau, d_s),
                np.full_like(tau, d_n),
            )
        angle = self.angle0 + tau * self.sweep
        return (
            self.centre[0] + self.radius * np.cos(angle),
            self.centre[1] + self.radius * np.sin(angle),
            -self.radius * np.sin(angle) * self.sweep,
            self.radius * np.cos(angle) * self.sweep,
        )


def _fillet(
    before: tuple[float, float],
    corner: tuple[float, float],
    after: tuple[float, float],
    radius: float,
) -> tuple[tuple[float, float], _Piece, tuple[float, float]]:
    """Round the corner ``before -> corner -> after`` with an arc of radius ``radius``."""
    u = np.array(before, dtype=float) - np.array(corner, dtype=float)
    v = np.array(after, dtype=float) - np.array(corner, dtype=float)
    len_u, len_v = (float(np.linalg.norm(u)), float(np.linalg.norm(v)))
    u, v = (u / len_u, v / len_v)
    cos_half = float(np.clip(np.dot(u, v), -1.0, 1.0))
    half = 0.5 * float(np.arccos(cos_half))
    tan_half = float(np.tan(half))
    radius = min(radius, 0.5 * len_u * tan_half, 0.5 * len_v * tan_half)
    offset = radius / tan_half
    entry = np.array(corner, dtype=float) + offset * u
    exit_ = np.array(corner, dtype=float) + offset * v
    bisector = u + v
    bisector /= np.linalg.norm(bisector)
    centre = np.array(corner, dtype=float) + radius / float(np.sin(half)) * bisector
    angle0 = float(np.arctan2(entry[1] - centre[1], entry[0] - centre[0]))
    angle1 = float(np.arctan2(exit_[1] - centre[1], exit_[0] - centre[0]))
    sweep = (angle1 - angle0 + np.pi) % TWO_PI - np.pi
    arc = _Piece(
        start=(float(entry[0]), float(entry[1])),
        end=(float(exit_[0]), float(exit_[1])),
        centre=(float(centre[0]), float(centre[1])),
        radius=radius,
        angle0=angle0,
        sweep=float(sweep),
    )
    return ((float(entry[0]), float(entry[1])), arc, (float(exit_[0]), float(exit_[1])))


def _fin_outline(fins: FinProfile) -> list[_Piece]:
    """The outline of one fin in wall coordinates, centred on ``s = 0``."""
    half_base = 0.5 * fins.base_width
    half_top = 0.5 * fins.top_width
    height = fins.height
    corners = [
        (-half_base, 0.0),
        (-half_top, height),
        (half_top, height),
        (half_base, 0.0),
    ]
    radius = fins.corner_radius
    if radius <= 0.0:
        return [
            _Piece(start=corners[index], end=corners[index + 1])
            for index in range(len(corners) - 1)
        ]
    outer = 4.0 * radius
    chain = [(-half_base - outer, 0.0), *corners, (half_base + outer, 0.0)]
    pieces: list[_Piece] = []
    node = chain[0]
    for index in range(1, len(chain) - 1):
        entry, arc, exit_ = _fillet(
            chain[index - 1], chain[index], chain[index + 1], radius
        )
        pieces.append(_Piece(start=node, end=entry))
        pieces.append(arc)
        node = exit_
    pieces.append(_Piece(start=node, end=chain[-1]))
    return pieces[1:-1]


class FinnedSection:
    """The wall of one cross-section: a base curve plus ``n_fin`` fins with a twist law."""

    def __init__(
        self,
        curve: BaseCurve,
        fins: FinProfile,
        n_fin: int,
        twist: str,
        twist_angle: float,
        L: float,
        phase: float = 0.0,
    ) -> None:
        if twist not in TWISTS:
            raise ValueError(f"unknown twist law {twist!r}; choose from {TWISTS}")
        n_fin = int(n_fin)
        if n_fin < 0:
            raise ValueError(
                f"n_fin must be >= 0 (0 is the smooth section), got {n_fin!r}"
            )
        L = float(L)
        if L <= 0.0:
            raise ValueError(f"the domain length L must be positive, got {L!r}")
        twist_angle = float(twist_angle)
        if abs(twist_angle) > MAX_TWIST_ANGLE:
            raise ValueError(
                f"Twist angle {twist_angle!r} is outside the supported range in radians."
            )
        if twist == "continuous" and n_fin > 0:
            turns = twist_angle * n_fin / TWO_PI
            if abs(turns - round(turns)) > 1e-09:
                raise ValueError(
                    f"Continuous twist is periodic only for twist_angle = 2 pi k / n_fin; {twist_angle!r} rad with n_fin = {n_fin} gives k = {turns!r}"
                )
        self.curve = curve
        self.fins = fins
        self.n_fin = n_fin
        self.twist = twist
        self.twist_angle = twist_angle
        self.L = L
        self.phase = float(phase)
        self._outline = _fin_outline(fins) if n_fin > 0 else []

    def __repr__(self) -> str:
        return f"FinnedSection(curve={self.curve!r}, n_fin={self.n_fin}, twist={self.twist!r}, twist_angle={self.twist_angle!r}, L={self.L!r}, phase={self.phase!r})"

    def theta(self, x: float) -> float:
        """The twist law ``theta(x)`` in radians."""
        if self.twist == "straight":
            return 0.0
        if self.twist == "continuous":
            return self.twist_angle * float(x) / self.L
        station = float(x) % self.L
        if station < 0.5 * self.L:
            return self.twist_angle * (2.0 * station / self.L)
        return self.twist_angle * (2.0 - 2.0 * station / self.L)

    def fin_shift(self, x: float) -> float:
        """Arc-length shift of the fins at station ``x``: ``P_0 theta(x) / 2 pi``."""
        return self.curve.perimeter * self.theta(float(x)) / TWO_PI

    def fin_centres(self, x: float) -> NDArray[np.float64]:
        """Arc lengths of the fin centres at station ``x``, modulo ``P_0``."""
        perimeter = self.curve.perimeter
        if self.n_fin == 0:
            return np.empty(0, dtype=float)
        origin = perimeter * self.phase / TWO_PI + self.fin_shift(x)
        return np.mod(
            origin + np.arange(self.n_fin) * perimeter / self.n_fin, perimeter
        )

    def _wall_pieces(self, x: float) -> tuple[list[_Piece], NDArray[np.float64]]:
        """The outline pieces of one fin and the fin centre offsets at station ``x``."""
        return (self._outline, self.fin_centres(x))

    @staticmethod
    def _n_intervals(length: float, spacing: float) -> int:
        """Number of equal intervals of length closest to ``spacing`` on a piece."""
        return max(1, int(np.floor(length / spacing + 0.5)))

    def wall_coordinates(self, x: float, ds: float) -> tuple[NDArray[np.float64], ...]:
        """Wall nodes at station ``x`` in wall coordinates."""
        if ds <= 0.0:
            raise ValueError(f"the vertex spacing ds must be positive, got {ds!r}")
        perimeter = self.curve.perimeter
        if self.n_fin == 0:
            count = self._n_intervals(perimeter, ds)
            s = np.arange(count) * (perimeter / count)
            return (s, np.zeros_like(s))
        outline, centres = self._wall_pieces(x)
        pitch = perimeter / self.n_fin
        local_s: list[NDArray[np.float64]] = []
        local_n: list[NDArray[np.float64]] = []
        for piece in outline:
            count = self._n_intervals(piece.length, ds)
            tau = np.arange(count) / count
            piece_s, piece_n, _, _ = piece.evaluate(tau)
            local_s.append(piece_s)
            local_n.append(piece_n)
        gap_start = outline[-1].end[0]
        gap_end = outline[0].start[0] + pitch
        count = self._n_intervals(gap_end - gap_start, ds)
        tau = np.arange(count) / count
        local_s.append(gap_start + tau * (gap_end - gap_start))
        local_n.append(np.zeros(count))
        template_s = np.concatenate(local_s)
        template_n = np.concatenate(local_n)
        s = np.mod((centres[:, None] + template_s[None, :]).ravel(), perimeter)
        n = np.tile(template_n, self.n_fin)
        return (s, n)

    def wall_nodes(self, x: float, ds: float) -> tuple[NDArray[np.float64], ...]:
        """Wall nodes at station ``x``: ``(points, s, n)``."""
        s, n = self.wall_coordinates(x, ds)
        return (self.curve.wall_point(s, n), s, n)

    def wall_polygon(self, x: float, ds: float) -> NDArray[np.float64]:
        return self.wall_nodes(x, ds)[0]

    def _outline_integrals(self, x: float) -> tuple[float, float]:
        """Exact area under one fin and length of one fin outline, in the cross-section."""
        nodes, weights = np.polynomial.legendre.leggauss(_GAUSS_ORDER)
        tau = 0.5 * (nodes + 1.0)
        weights = 0.5 * weights
        centres = self.fin_centres(x)
        area = 0.0
        length = 0.0
        for piece in self._outline:
            piece_s, piece_n, d_s, d_n = piece.evaluate(tau)
            s = np.mod(centres[:, None] + piece_s[None, :], self.curve.perimeter)
            kappa = self.curve.curvature(s.ravel()).reshape(s.shape)
            jacobian = 1.0 - kappa * piece_n[None, :]
            area += float(
                np.sum(
                    weights[None, :]
                    * (piece_n[None, :] - 0.5 * kappa * piece_n[None, :] ** 2)
                    * d_s[None, :]
                )
            )
            length += float(
                np.sum(
                    weights[None, :] * np.hypot(jacobian * d_s[None, :], d_n[None, :])
                )
            )
        return (area, length)

    def fluid_area(self, x: float) -> float:
        """Cross-sectional fluid area at station ``x``."""
        if self.n_fin == 0:
            return self.curve.area
        area, _ = self._outline_integrals(x)
        return self.curve.area - area

    def wetted_perimeter(self, x: float) -> float:
        """Wetted perimeter at station ``x``: base wall minus footprints plus fins."""
        if self.n_fin == 0:
            return self.curve.perimeter
        _, length = self._outline_integrals(x)
        footprint = self.n_fin * (self._outline[-1].end[0] - self._outline[0].start[0])
        return self.curve.perimeter - footprint + length


def make_section(
    curve: BaseCurve,
    *,
    n_fin: int = 0,
    height: float = 0.015,
    base_width: float | None = None,
    top_width: float | None = None,
    corner_radius: float = 0.0,
    twist: Literal["straight", "continuous", "alternating"] = "straight",
    twist_angle: float = 0.0,
    length: float = 8.8,
    phase: float = 0.0,
) -> FinnedSection:
    """Convenience constructor for a :class:`FinnedSection` from scalar parameters."""
    fins = FinProfile(
        height=height,
        base_width=base_width,
        top_width=top_width,
        corner_radius=corner_radius,
    )
    return FinnedSection(
        curve=curve,
        fins=fins,
        n_fin=n_fin,
        twist=twist,
        twist_angle=twist_angle,
        L=length,
        phase=phase,
    )
