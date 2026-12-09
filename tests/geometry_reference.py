from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.spatial import cKDTree

TWO_PI = 2.0 * np.pi
N_SAMPLES = 200001


@dataclass(frozen=True)
class CurveCase:
    name: str
    base: str
    aspect_ratio: float
    asymmetry: float


CURVE_CASES: tuple[CurveCase, ...] = (
    CurveCase("circle", "circle", 1.0, 0.0),
    CurveCase("ellipse_ar2", "ellipse", 2.0, 0.0),
    CurveCase("egg_ar15_eps02", "egg", 1.5, 0.2),
)
FIN_HEIGHT = 0.015
FIN_BASE_WIDTH = 2.0 * FIN_HEIGHT
FIN_TOP_WIDTH = 0.7 * FIN_HEIGHT
N_FIN = 16
L_SMOOTH = 8.8
L_ALT16 = 35.0
TWIST_LAWS: tuple[str, ...] = ("straight", "continuous", "alternating")
TWIST_ANGLE = TWO_PI
MAX_CORE_CELL_SIZE: dict[str, float] = {
    "coarse": 1.0 / 40.0,
    "base": 1.0 / 58.0,
    "fine": 1.0 / 58.0,
}
MIN_CELLS_ACROSS_FIN_HEIGHT: dict[str, int] = {"coarse": 3, "base": 4, "fine": 6}


def _parametrisation(
    base: str, a: float, b: float, eps: float, t: np.ndarray
) -> tuple[np.ndarray, ...]:
    cos_t, sin_t = (np.cos(t), np.sin(t))
    if base == "circle":
        return (a * cos_t, a * sin_t, -a * sin_t, a * cos_t, -a * cos_t, -a * sin_t)
    if base == "ellipse":
        return (a * cos_t, b * sin_t, -a * sin_t, b * cos_t, -a * cos_t, -b * sin_t)
    if base == "egg":
        return (
            a * cos_t,
            b * (sin_t + 0.5 * eps * np.sin(2.0 * t)),
            -a * sin_t,
            b * (cos_t + eps * np.cos(2.0 * t)),
            -a * cos_t,
            b * (-sin_t - 2.0 * eps * np.sin(2.0 * t)),
        )
    raise ValueError(f"unknown base curve {base!r}")


class RefCurve:
    def __init__(
        self, base: str, aspect_ratio: float = 1.0, asymmetry: float = 0.0
    ) -> None:
        self.base = base
        self.aspect_ratio = float(aspect_ratio)
        self.asymmetry = float(asymmetry)
        scale = 1.0 / self._raw_hydraulic_diameter()
        self.a = scale
        self.b = scale / self.aspect_ratio
        t = np.linspace(0.0, TWO_PI, N_SAMPLES)
        y, z, dy, dz, ddy, ddz = _parametrisation(
            base, self.a, self.b, self.asymmetry, t
        )
        speed = np.hypot(dy, dz)
        self.perimeter = float(np.mean(speed[:-1]) * TWO_PI)
        self.area = float(0.5 * np.mean((y * dz - z * dy)[:-1]) * TWO_PI)
        self.hydraulic_diameter = 4.0 * self.area / self.perimeter
        arc = np.concatenate(([0.0], cumulative_simpson(speed, x=t)))
        self._t = t
        self._s = arc * (self.perimeter / arc[-1])
        self._xy = np.column_stack([y, z])
        self._kappa = (dy * ddz - dz * ddy) / speed**3
        stride = 20
        self._tree = cKDTree(self._xy[::stride])
        self._tree_s = self._s[::stride]

    def _raw_hydraulic_diameter(self) -> float:
        t = np.linspace(0.0, TWO_PI, N_SAMPLES)
        y, z, dy, dz, _, _ = _parametrisation(
            self.base, 1.0, 1.0 / self.aspect_ratio, self.asymmetry, t
        )
        speed = np.hypot(dy, dz)
        perimeter = np.mean(speed[:-1]) * TWO_PI
        area = 0.5 * np.mean((y * dz - z * dy)[:-1]) * TWO_PI
        return float(4.0 * area / perimeter)

    def _speed(self, t: np.ndarray) -> np.ndarray:
        _, _, dy, dz, _, _ = _parametrisation(
            self.base, self.a, self.b, self.asymmetry, t
        )
        return np.hypot(dy, dz)

    def _t_of_s(self, s: np.ndarray) -> np.ndarray:
        s = np.mod(s, self.perimeter)
        index = np.clip(np.searchsorted(self._s, s) - 1, 0, N_SAMPLES - 2)
        t_node, s_node = (self._t[index], self._s[index])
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

    def frame(self, s: np.ndarray | float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = self._t_of_s(np.atleast_1d(np.asarray(s, dtype=float)))
        y, z, dy, dz, _, _ = _parametrisation(
            self.base, self.a, self.b, self.asymmetry, t
        )
        speed = np.hypot(dy, dz)
        tangent = np.column_stack([dy / speed, dz / speed])
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        return (np.column_stack([y, z]), tangent, normal)

    def point(self, s: np.ndarray | float) -> np.ndarray:
        return self.frame(s)[0]

    def normal(self, s: np.ndarray | float) -> np.ndarray:
        return self.frame(s)[2]

    def curvature(self, s: np.ndarray | float) -> np.ndarray:
        return np.interp(
            np.mod(np.atleast_1d(np.asarray(s, float)), self.perimeter),
            self._s,
            self._kappa,
        )

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        _, idx = self._tree.query(pts)
        s = self._tree_s[idx]
        for _ in range(4):
            position, tangent, _ = self.frame(s)
            s = s + np.einsum("ij,ij->i", pts - position, tangent)
        position, _, normal = self.frame(s)
        n = np.einsum("ij,ij->i", pts - position, normal)
        return (np.mod(s, self.perimeter), n)


@cache
def ref_curve(base: str, aspect_ratio: float = 1.0, asymmetry: float = 0.0) -> RefCurve:
    return RefCurve(base, aspect_ratio, asymmetry)


def ref_curve_for(case: CurveCase) -> RefCurve:
    return ref_curve(case.base, case.aspect_ratio, case.asymmetry)


def trapezoid_area(height: float, base_width: float, top_width: float) -> float:
    return 0.5 * height * (base_width + top_width)


def trapezoid_slant(height: float, base_width: float, top_width: float) -> float:
    return float(np.hypot(height, 0.5 * (base_width - top_width)))


def theta_reference(x: float, twist: str, twist_angle: float, length: float) -> float:
    if twist == "straight":
        return 0.0
    if twist == "continuous":
        return twist_angle * x / length
    if twist == "alternating":
        if x < 0.5 * length:
            return twist_angle * (2.0 * x / length)
        return twist_angle * (2.0 - 2.0 * x / length)
    raise ValueError(f"unknown twist law {twist!r}")


def fin_shift(theta: float, perimeter: float) -> float:
    return perimeter * theta / TWO_PI


def open_polygon(polygon: np.ndarray) -> np.ndarray:
    poly = np.asarray(polygon, dtype=float)
    if len(poly) > 1 and np.allclose(poly[0], poly[-1], rtol=0.0, atol=1e-12):
        return poly[:-1]
    return poly


def signed_area(polygon: np.ndarray) -> float:
    poly = open_polygon(polygon)
    y, z = (poly[:, 0], poly[:, 1])
    return float(0.5 * np.sum(y * np.roll(z, -1) - np.roll(y, -1) * z))


def edge_lengths(polygon: np.ndarray) -> np.ndarray:
    poly = open_polygon(polygon)
    return np.linalg.norm(np.roll(poly, -1, axis=0) - poly, axis=1)


def perimeter_of(polygon: np.ndarray) -> float:
    return float(np.sum(edge_lengths(polygon)))


def _point_segment_distance(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> np.ndarray:
    seg = ends - starts
    length2 = np.einsum("ij,ij->i", seg, seg)
    length2 = np.where(length2 > 0.0, length2, 1.0)
    delta = points[:, None, :] - starts[None, :, :]
    u = np.clip(np.einsum("ikj,kj->ik", delta, seg) / length2[None, :], 0.0, 1.0)
    foot = starts[None, :, :] + u[:, :, None] * seg[None, :, :]
    return np.min(np.linalg.norm(points[:, None, :] - foot, axis=2), axis=1)


def polygon_distance(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = (open_polygon(a), open_polygon(b))
    da = _point_segment_distance(pa, pb, np.roll(pb, -1, axis=0))
    db = _point_segment_distance(pb, pa, np.roll(pa, -1, axis=0))
    return float(max(da.max(), db.max()))


def rotate(points: np.ndarray, angle: float) -> np.ndarray:
    cos_a, sin_a = (np.cos(angle), np.sin(angle))
    matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return np.asarray(points, dtype=float) @ matrix.T


@dataclass(frozen=True)
class MeasuredFin:
    centre_s: float
    base_width: float
    height: float
    n_vertices: int


def measure_fins(
    polygon: np.ndarray, curve: RefCurve, *, height: float, n_tol_factor: float = 0.001
) -> list[MeasuredFin]:
    poly = open_polygon(polygon)
    s, n = curve.project(poly)
    on_fin = n > n_tol_factor * height
    if not on_fin.any():
        return []
    if on_fin.all():
        raise AssertionError(
            "every wall vertex stands off the base curve: no fin feet found"
        )
    start = int(np.argmax(~on_fin))
    order = np.roll(np.arange(len(poly)), -start)
    flags = on_fin[order]
    fins: list[MeasuredFin] = []
    index = 0
    count = len(order)
    while index < count:
        if not flags[index]:
            index += 1
            continue
        first = index
        while index < count and flags[index]:
            index += 1
        run = order[first:index]
        left = order[first - 1]
        right = order[index % count]
        s_left, s_right = (s[left], s[right])
        width = (s_right - s_left) % curve.perimeter
        fins.append(
            MeasuredFin(
                centre_s=(s_left + 0.5 * width) % curve.perimeter,
                base_width=float(width),
                height=float(n[run].max()),
                n_vertices=len(run),
            )
        )
    return sorted(fins, key=lambda fin: fin.centre_s)


def centred_modulo(values: np.ndarray | float, period: float) -> np.ndarray:
    return np.mod(np.asarray(values, dtype=float) + 0.5 * period, period) - 0.5 * period
