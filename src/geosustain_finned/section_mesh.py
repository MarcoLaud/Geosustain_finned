"""Boundary-fitted cross-sectional meshes for layered ducts."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from geosustain_finned.geometry import BASE_WIDTH_RATIO, TWO_PI, FinnedSection

FIN_HEIGHT = 0.015

ALT16_LENGTH = 35.0

LEVELS: dict[str, dict[str, float]] = {
    "coarse": {
        "first_cell_height": 0.006,
        "growth": 1.2,
        "wall_spacing_fin": 0.005,
        "axial_spacing": 1.0 / 20.0,
        "core_cell_size": 1.0 / 40.0,
        "cells_across_fin_height": 3,
    },
    "base": {
        "first_cell_height": 0.004,
        "growth": 1.15,
        "wall_spacing_fin": 0.003,
        "axial_spacing": 1.0 / 32.0,
        "core_cell_size": 1.0 / 58.0,
        "cells_across_fin_height": 4,
    },
    "fine": {
        "first_cell_height": 0.0025,
        "growth": 1.12,
        "wall_spacing_fin": 0.002,
        "axial_spacing": 1.0 / 48.0,
        "core_cell_size": 1.0 / 80.0,
        "cells_across_fin_height": 6,
    },
}

_REQUIRED_LEVEL_KEYS = (
    "first_cell_height",
    "growth",
    "wall_spacing_fin",
    "axial_spacing",
)


@dataclass(frozen=True)
class MarchSettings:
    """Dissipation and control schedule of the inward march."""

    direction_passes: int = 4
    direction_weight: float = 0.5
    position_passes: int = 4
    position_weight: float = 0.5
    position_start: int = 1
    spacing_low: float = 0.6
    spacing_high: float = 1.6
    spacing_passes: int = 6
    spacing_relax: float = 0.6
    homothety_start: float = 0.05
    homothety_full: float = 0.3
    angle_limit: float = 0.25
    coarsen_ratio: float = 1.6
    coarsen_min_radius: float = 4.0
    coarsen_smoothing: float = 0.25
    min_ring_nodes: int = 8
    cap_factor: float = 1.0
    shrink_limit: float = 0.5
    max_rings: int = 400
    core_aspect_limit: float = 2.3
    core_block_lambda: float = 0.5
    core_front_passes: int = 8
    core_smoothing_tol: float = 0.0001
    core_smoothing_relax: float = 0.0
    core_smoothing_max_sweeps: int = 20000
    fin_zone_height: float = 2.0
    fin_zone_length: float = 0.12
    fin_zone_max_passes: int = 96


DEFAULT_MARCH = MarchSettings()


@dataclass
class Mesh2D:
    points: NDArray[np.float64]
    cells: list[NDArray[np.int64]]
    wall_nodes: NDArray[np.int64]
    wall_s: NDArray[np.float64]
    level: dict[str, float]
    cell_offsets: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(1, dtype=np.int64)
    )
    cell_nodes: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(0, dtype=np.int64)
    )
    ring_offsets: NDArray[np.int64] = field(
        default_factory=lambda: np.zeros(1, dtype=np.int64)
    )
    ring_depth: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(1, dtype=float)
    )

    @property
    def n_cells(self) -> int:
        """Number of cells in the section."""
        return len(self.cells)

    @property
    def n_points(self) -> int:
        """Number of nodes in the section."""
        return len(self.points)


def resolve_level(level: str | dict) -> dict[str, float]:
    """Resolve a level name or an explicit dict into the dict a mesh records."""
    if isinstance(level, str):
        if level not in LEVELS:
            raise ValueError(
                f"unknown mesh level {level!r}; choose from {sorted(LEVELS)} (or pass an explicit dict of the table's columns)"
            )
        return _with_derived_columns(dict(LEVELS[level]))
    if not isinstance(level, dict):
        raise ValueError(
            f"the mesh level must be one of {sorted(LEVELS)} or a dict, got {type(level).__name__}"
        )
    missing = [key for key in _REQUIRED_LEVEL_KEYS if key not in level]
    if missing:
        raise ValueError(
            f"the explicit level dict is missing the mesh parameters {missing}"
        )
    resolved = dict(level)
    spacing = float(resolved["wall_spacing_fin"])
    resolved.setdefault("core_cell_size", max(spacing, 1.0 / 58.0))
    resolved.setdefault("cells_across_fin_height", 3)
    return _with_derived_columns(resolved)


def _with_derived_columns(level: dict[str, float]) -> dict[str, float]:
    """Add two derived columns to a resolved level, if it does not carry them."""
    derived = dict(level)
    derived.setdefault(
        "cells_across_fin_base",
        round(BASE_WIDTH_RATIO * FIN_HEIGHT / float(derived["wall_spacing_fin"])),
    )
    derived.setdefault(
        "n_layers_L35", round(ALT16_LENGTH / float(derived["axial_spacing"]))
    )
    return derived


def _edge_lengths(ring: NDArray[np.float64]) -> NDArray[np.float64]:
    """Lengths of the closed ring's edges, edge ``i`` running from node ``i`` to ``i + 1``."""
    return np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)


def _node_directions(ring: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mitred inward marching direction of every node of a counter-clockwise ring."""
    edge = np.roll(ring, -1, axis=0) - ring
    length = np.linalg.norm(edge, axis=1)
    length = np.where(length > 0.0, length, 1.0)
    edge_normal = np.column_stack([-edge[:, 1], edge[:, 0]]) / length[:, None]
    direction = edge_normal + np.roll(edge_normal, 1, axis=0)
    norm = np.linalg.norm(direction, axis=1)
    norm = np.where(norm > 1e-12, norm, 1.0)
    direction = direction / norm[:, None]
    cosine = np.einsum("ij,ij->i", direction, edge_normal)
    return direction / np.clip(cosine, 0.5, 1.0)[:, None]


def _smooth(
    values: NDArray[np.float64], passes: int, weight: float
) -> NDArray[np.float64]:
    """``passes`` Jacobi sweeps of the periodic 3-point smoother on a ring quantity."""
    out = values
    for _ in range(passes):
        out = (1.0 - weight) * out + 0.5 * weight * (
            np.roll(out, 1, axis=0) + np.roll(out, -1, axis=0)
        )
    return out


def _polygon_centroid(ring: NDArray[np.float64]) -> NDArray[np.float64]:
    """Area centroid of a closed polygon (a node mean is biased where nodes are dense)."""
    nxt = np.roll(ring, -1, axis=0)
    cross = ring[:, 0] * nxt[:, 1] - nxt[:, 0] * ring[:, 1]
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-18:
        return ring.mean(axis=0)
    return (np.sum((ring + nxt) * cross[:, None], axis=0) / (6.0 * area)).astype(float)


def _relax_spacing(
    ring: NDArray[np.float64], settings: MarchSettings
) -> NDArray[np.float64]:
    """Pull only the out-of-band node spacings of a ring back towards the band."""
    out = ring
    for _ in range(settings.spacing_passes):
        edge = np.roll(out, -1, axis=0) - out
        length = np.linalg.norm(edge, axis=1)
        mean = float(length.mean())
        wanted = np.clip(
            length, settings.spacing_low * mean, settings.spacing_high * mean
        )
        delta = wanted - length
        if not np.any(delta != 0.0):
            break
        tangent = np.roll(out, -1, axis=0) - np.roll(out, 1, axis=0)
        norm = np.linalg.norm(tangent, axis=1)
        norm = np.where(norm > 1e-14, norm, 1.0)
        tangent = tangent / norm[:, None]
        shift = 0.5 * (np.roll(delta, 1) - delta)
        out = out + (settings.spacing_relax * shift)[:, None] * tangent
    return out


def _advance_ring(
    ring: NDArray[np.float64],
    step: float,
    index: int,
    depth_fraction: float,
    settings: MarchSettings,
) -> NDArray[np.float64]:
    """One inward march of a closed ring by ``step``, with the regularisation of the module."""
    direction = _smooth(
        _node_directions(ring), settings.direction_passes, settings.direction_weight
    )
    new = ring + step * direction
    if index >= settings.position_start:
        new = _smooth(new, settings.position_passes, settings.position_weight)
    new = _relax_spacing(new, settings)
    gamma = float(
        np.clip(
            (depth_fraction - settings.homothety_start)
            / max(settings.homothety_full - settings.homothety_start, 1e-12),
            0.0,
            1.0,
        )
    )
    if gamma > 0.0:
        centre = _polygon_centroid(ring)
        offset_new = new - centre
        radius_new = np.maximum(np.linalg.norm(offset_new, axis=1), 1e-14)
        radius_old = np.maximum(np.linalg.norm(ring - centre, axis=1), 1e-14)
        factor = float(np.clip(radius_new.mean() / radius_old.mean(), 0.05, 1.0))
        offset_old = ring - centre
        theta_old = np.unwrap(np.arctan2(offset_old[:, 1], offset_old[:, 0]))
        star = (
            np.all(np.diff(theta_old) > 0.0)
            and 0.0 < theta_old[-1] - theta_old[0] < TWO_PI
        )
        if not star:
            new = (1.0 - gamma) * new + gamma * (centre + factor * (ring - centre))
        else:
            raw = np.arctan2(offset_new[:, 1], offset_new[:, 0])
            drift = np.mod(raw - theta_old + np.pi, TWO_PI) - np.pi
            gap = np.diff(theta_old, prepend=theta_old[-1] - TWO_PI)
            room = settings.angle_limit * np.minimum(gap, np.roll(gap, -1))
            theta = (
                theta_old
                + gamma * np.clip(drift, -room, room)
                + (1.0 - gamma) * (drift - np.clip(drift, -room, room))
            )
            table_x = np.append(theta_old, theta_old[0] + TWO_PI)
            table_y = np.append(radius_old, radius_old[0])
            wrapped = theta_old[0] + np.mod(theta - theta_old[0], TWO_PI)
            target = np.interp(wrapped, table_x, table_y)
            radius = (1.0 - gamma) * radius_new + gamma * factor * target
            new = centre + radius[:, None] * np.column_stack(
                [np.cos(theta), np.sin(theta)]
            )
    return new


def _strip_cells(
    outer_ids: NDArray[np.int64], inner_ids: NDArray[np.int64], cuts: NDArray[np.int64]
) -> list[NDArray[np.int64]]:
    """Cells between two rings."""
    n_outer = len(outer_ids)
    n_inner = len(inner_ids)
    cells: list[NDArray[np.int64]] = []
    for j in range(n_inner):
        start = int(cuts[j])
        stop = int(cuts[(j + 1) % n_inner])
        span = (stop - start) % n_outer
        if span == 0:
            span = n_outer
        along = outer_ids[(start + np.arange(span + 1)) % n_outer]
        cells.append(
            np.concatenate(
                [along, [inner_ids[(j + 1) % n_inner], inner_ids[j]]]
            ).astype(np.int64)
        )
    return cells


def _flat_cells(
    cells: Sequence[NDArray[np.int64]],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """``(cell_offsets, cell_nodes)``: the cell list as one flat node array plus its offsets."""
    count = len(cells)
    offsets = np.zeros(count + 1, dtype=np.int64)
    if count == 0:
        return (offsets, np.zeros(0, dtype=np.int64))
    offsets[1:] = np.cumsum(
        np.fromiter((len(nodes) for nodes in cells), np.int64, count)
    )
    return (offsets, np.concatenate(cells).astype(np.int64, copy=False))


def _size_groups(offsets: NDArray[np.int64]) -> Iterator[tuple[int, NDArray[np.int64]]]:
    """``(node count, cell ids)`` for every distinct cell size."""
    sizes = np.diff(offsets)
    for size in np.unique(sizes):
        yield (int(size), np.flatnonzero(sizes == size))


def _cell_polygons(
    points: NDArray[np.float64],
    offsets: NDArray[np.int64],
    cell_nodes: NDArray[np.int64],
    size: int,
    ids: NDArray[np.int64],
) -> NDArray[np.float64]:
    """``(n_ids, size, 2)`` vertex coordinates of the cells ``ids``, all of ``size`` nodes."""
    index = offsets[ids][:, None] + np.arange(size, dtype=np.int64)
    return points[cell_nodes[index]]


def _signed_areas_flat(
    points: NDArray[np.float64],
    offsets: NDArray[np.int64],
    cell_nodes: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Shoelace area of every cell, one ``np.roll`` per cell *size* rather than per cell."""
    areas = np.empty(len(offsets) - 1, dtype=float)
    for size, ids in _size_groups(offsets):
        polygon = _cell_polygons(points, offsets, cell_nodes, size, ids)
        y, z = (polygon[:, :, 0], polygon[:, :, 1])
        areas[ids] = 0.5 * np.sum(
            y * np.roll(z, -1, axis=1) - np.roll(y, -1, axis=1) * z, axis=1
        )
    return areas


def _front_aspect(ring: NDArray[np.float64]) -> float:
    """Ratio of the front's principal extents used to choose the core meshing method."""
    offset = ring - _polygon_centroid(ring)
    values = np.linalg.eigvalsh(offset.T @ offset / len(offset))
    return float(np.sqrt(max(values[1], 0.0) / max(values[0], 1e-300)))


def _principal_frame(
    ring: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, float]:
    centre = _polygon_centroid(ring)
    offset = ring - centre
    values, vectors = np.linalg.eigh(offset.T @ offset / len(offset))
    order = np.argsort(values)[::-1]
    first, second = (vectors[:, order[0]], vectors[:, order[1]])
    if first[0] * second[1] - first[1] * second[0] < 0.0:
        second = -second
    return (
        centre,
        first,
        second,
        float(np.abs(offset @ first).max()),
        float(np.abs(offset @ second).max()),
    )


def _coons(
    south: NDArray[np.float64],
    north: NDArray[np.float64],
    west: NDArray[np.float64],
    east: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Transfinite (Coons) interpolation of the four sides into an ``(m+1, n+1, 2)`` block."""
    u = np.linspace(0.0, 1.0, len(south))[:, None, None]
    v = np.linspace(0.0, 1.0, len(west))[None, :, None]
    return (
        (1.0 - v) * south[:, None, :]
        + v * north[:, None, :]
        + (1.0 - u) * west[None, :, :]
        + u * east[None, :, :]
        - (
            (1.0 - u) * (1.0 - v) * south[0]
            + u * (1.0 - v) * south[-1]
            + (1.0 - u) * v * north[0]
            + u * v * north[-1]
        )
    )


def _block_quads(ids: NDArray[np.int64]) -> NDArray[np.int64]:
    """The quads of a structured ``(m+1, n+1)`` node block, counter-clockwise in ``(i, j)``."""
    return np.column_stack(
        [
            ids[:-1, :-1].ravel(),
            ids[1:, :-1].ravel(),
            ids[1:, 1:].ravel(),
            ids[:-1, 1:].ravel(),
        ]
    )


def _neighbour_table(
    quads: NDArray[np.int64], n_nodes: int
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """``(table, weight, count)``: up to four edge-neighbours of every node, self-padded."""
    forward = [quads[:, i] for i in range(4)]
    backward = [quads[:, (i + 1) % 4] for i in range(4)]
    left = np.concatenate(forward + backward)
    right = np.concatenate(backward + forward)
    key = left.astype(np.int64) * n_nodes + right
    order = np.argsort(key, kind="stable")
    left, right, key = (left[order], right[order], key[order])
    keep = np.ones(len(key), dtype=bool)
    keep[1:] = key[1:] != key[:-1]
    left, right = (left[keep], right[keep])
    count = np.bincount(left, minlength=n_nodes)
    if count.max() > 4:
        raise RuntimeError("a core-block node has more than four edge neighbours")
    slot = np.arange(len(left)) - np.repeat(np.cumsum(count) - count, count)
    table = np.repeat(np.arange(n_nodes, dtype=np.int64)[:, None], 4, axis=1)
    table[left, slot] = right
    weight = np.zeros((n_nodes, 4), dtype=float)
    weight[left, slot] = 1.0
    return (table, weight, np.maximum(count, 1).astype(float))


def _relax_block(
    points: NDArray[np.float64],
    quads: NDArray[np.int64],
    free: NDArray[np.bool_],
    colour: NDArray[np.int64],
    scale: float,
    settings: MarchSettings,
) -> NDArray[np.float64]:
    """Red-black Gauss-Seidel / SOR Laplace relaxation of the block's interior."""
    table, weight, count = _neighbour_table(quads, len(points))
    clash = (
        (weight > 0.0)
        & free[:, None]
        & free[table]
        & (colour[table] == colour[:, None])
    )
    if np.any(clash):
        raise RuntimeError(
            f"the core block's red-black colouring leaves {int(clash.sum()) // 2} monochromatic edges between free nodes"
        )
    omega = settings.core_smoothing_relax
    if omega <= 0.0:
        size = max(int(np.sqrt(len(points))), 2)
        omega = 2.0 / (1.0 + np.sin(np.pi / size))
    masks = [free & (colour == value) for value in (0, 1)]
    tolerance = settings.core_smoothing_tol * scale
    for _ in range(settings.core_smoothing_max_sweeps):
        movement = 0.0
        for mask in masks:
            neighbours = points[table[mask]] * weight[mask][:, :, None]
            delta = omega * (
                neighbours.sum(axis=1) / count[mask][:, None] - points[mask]
            )
            points[mask] += delta
            movement = max(movement, float(np.abs(delta).max(initial=0.0)))
        if movement < tolerance:
            break
    else:
        raise RuntimeError("the core block's relaxation did not converge")
    return points


def _core_block(
    ring: NDArray[np.float64], target: float, settings: MarchSettings
) -> tuple[NDArray[np.float64], NDArray[np.int64], dict[str, int]]:
    """Fill the inside of ``ring`` with a butterfly block; ``ring`` keeps ids ``0..N-1``."""
    n_ring = len(ring)
    centre, first, second, half_one, half_two = _principal_frame(ring)
    offset = ring - centre
    normalised = np.arctan2(offset @ second / half_two, offset @ first / half_one)

    def nearest(angle: float) -> int:
        return int(
            np.argmin(np.abs(np.mod(normalised - angle + np.pi, TWO_PI) - np.pi))
        )

    start = nearest(-0.25 * np.pi)
    span_one = (nearest(0.25 * np.pi) - start) % n_ring
    span_two = (nearest(0.75 * np.pi) - nearest(0.25 * np.pi)) % n_ring
    half = n_ring // 2
    count_one = int(round(0.5 * span_one * half / max(span_one + span_two, 1))) * 2
    count_one = max(2, min(half - 2, count_one))
    count_two = half - count_one
    corners = [
        start,
        (start + count_one) % n_ring,
        (start + count_one + count_two) % n_ring,
        (start + 2 * count_one + count_two) % n_ring,
    ]
    counts = [count_one, count_two, count_one, count_two]
    inner = np.array(
        [centre + settings.core_block_lambda * (ring[k] - centre) for k in corners]
    )
    gap = float(
        np.mean([np.linalg.norm(ring[corners[k]] - inner[k]) for k in range(4)])
    )
    layers = max(2, 2 * int(round(0.5 * gap / target)))
    points: list[NDArray[np.float64]] = [ring]
    colours: list[NDArray[np.int64]] = [np.zeros(n_ring, dtype=np.int64)]
    next_id = n_ring

    def register(
        block: NDArray[np.float64], parity: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        nonlocal next_id
        flat = np.asarray(block, dtype=float).reshape(-1, 2)
        ids = np.arange(next_id, next_id + len(flat), dtype=np.int64)
        next_id += len(flat)
        points.append(flat)
        colours.append(np.asarray(parity, dtype=np.int64).reshape(-1))
        return ids

    corner_parity = np.array(
        [0, count_one % 2, (count_one + count_two) % 2, count_two % 2]
    )
    corner_ids = register(inner, corner_parity)
    side_points: dict[int, NDArray[np.float64]] = {}
    side_inner: dict[int, NDArray[np.int64]] = {}
    for k in range(4):
        a, b = (inner[k], inner[(k + 1) % 4])
        side_points[k] = a + np.linspace(0.0, 1.0, counts[k] + 1)[:, None] * (b - a)
        parity = np.arange(1, counts[k], dtype=np.int64) % 2
        side_inner[k] = (
            register(side_points[k][1:-1], parity)
            if counts[k] > 1
            else np.zeros(0, np.int64)
        )

    def side_ids(k: int) -> NDArray[np.int64]:
        return np.concatenate(
            [[corner_ids[k]], side_inner[k], [corner_ids[(k + 1) % 4]]]
        )

    radial_points: dict[int, NDArray[np.float64]] = {}
    radial_inner: dict[int, NDArray[np.int64]] = {}
    for k in range(4):
        a, b = (ring[corners[k]], inner[k])
        radial_points[k] = a + np.linspace(0.0, 1.0, layers + 1)[:, None] * (b - a)
        parity = np.arange(1, layers, dtype=np.int64) % 2
        radial_inner[k] = register(radial_points[k][1:-1], parity)

    def radial_ids(k: int) -> NDArray[np.int64]:
        return np.concatenate([[corners[k]], radial_inner[k], [corner_ids[k]]])

    quads: list[NDArray[np.int64]] = []
    for k in range(4):
        size = counts[k]
        outer = np.array(
            [(corners[k] + t) % n_ring for t in range(size + 1)], dtype=np.int64
        )
        patch = _coons(
            ring[outer], side_points[k], radial_points[k], radial_points[(k + 1) % 4]
        )
        ids = np.zeros((size + 1, layers + 1), dtype=np.int64)
        ids[:, 0] = outer
        ids[:, -1] = side_ids(k)
        ids[0, :] = radial_ids(k)
        ids[-1, :] = radial_ids((k + 1) % 4)
        if size > 1 and layers > 1:
            parity = (np.arange(1, size)[:, None] + np.arange(1, layers)[None, :]) % 2
            ids[1:-1, 1:-1] = register(patch[1:-1, 1:-1], parity).reshape(
                size - 1, layers - 1
            )
        quads.append(_block_quads(ids))
    sides = [side_ids(k) for k in range(4)]
    stacked = np.vstack(points)
    patch = _coons(
        stacked[sides[0]],
        stacked[sides[2]][::-1],
        stacked[sides[3]][::-1],
        stacked[sides[1]],
    )
    ids = np.zeros((count_one + 1, count_two + 1), dtype=np.int64)
    ids[:, 0] = sides[0]
    ids[-1, :] = sides[1]
    ids[:, -1] = sides[2][::-1]
    ids[0, :] = sides[3][::-1]
    if count_one > 1 and count_two > 1:
        parity = (
            np.arange(1, count_one)[:, None] + np.arange(1, count_two)[None, :]
        ) % 2
        ids[1:-1, 1:-1] = register(patch[1:-1, 1:-1], parity).reshape(
            count_one - 1, count_two - 1
        )
    quads.append(_block_quads(ids))
    node_points = np.vstack(points)
    node_colour = np.concatenate(colours)
    cells = np.vstack(quads)
    free = np.ones(len(node_points), dtype=bool)
    free[:n_ring] = False
    scale = float(np.mean(_edge_lengths(ring)))
    node_points = _relax_block(node_points, cells, free, node_colour, scale, settings)
    info = {
        "core_block_nodes_on_front": n_ring,
        "core_block_i": count_one,
        "core_block_j": count_two,
        "core_block_layers": layers,
        "core_block_cells": len(cells),
    }
    return (node_points, cells, info)


def _fin_zone_passes(
    ring: NDArray[np.float64], fin_height: float, settings: MarchSettings
) -> int:
    """Passes of the 3-point smoother that diffuse over ``fin_zone_length * h`` on this ring."""
    spacing = float(np.mean(_edge_lengths(ring)))
    if spacing <= 0.0:
        return 0
    wanted = settings.fin_zone_length * fin_height / spacing
    passes = int(np.ceil(2.0 * wanted * wanted / max(settings.position_weight, 1e-12)))
    return int(np.clip(passes, 0, settings.fin_zone_max_passes))


def _trim_to_multiple_of_four(
    ring: NDArray[np.float64], cuts: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Drop up to three nodes from the front so that a structured block can close it."""
    surplus = len(ring) % 4
    if surplus == 0:
        return (ring, cuts)
    order = np.argsort(_edge_lengths(ring), kind="stable")
    drop = np.sort(order[:surplus])
    keep = np.ones(len(ring), dtype=bool)
    keep[drop] = False
    return (ring[keep], cuts[keep])


def make_section_mesh(
    section: FinnedSection,
    level: str | dict = "base",
    *,
    settings: MarchSettings = DEFAULT_MARCH,
) -> Mesh2D:
    resolved = resolve_level(level)
    spacing = float(resolved["wall_spacing_fin"])
    growth = float(resolved["growth"])
    step = float(resolved["first_cell_height"])
    core = float(resolved["core_cell_size"])
    wall_points, wall_s, _ = section.wall_nodes(0.0, spacing)
    scale = float(np.sqrt(max(section.fluid_area(0.0), 1e-12) / np.pi))
    fin_height = float(section.fins.height) if section.n_fin else 0.0
    fin_zone = settings.fin_zone_height * fin_height
    rings: list[NDArray[np.float64]] = [wall_points]
    cuts_per_ring: list[NDArray[np.int64]] = []
    depths: list[float] = [0.0]
    ring = wall_points
    depth = 0.0
    switched = False
    for index in range(settings.max_rings):
        if len(rings) > 1 and _front_aspect(ring) > settings.core_aspect_limit:
            switched = True
            break
        inner_radius = float(np.min(np.linalg.norm(ring - ring.mean(axis=0), axis=1)))
        if inner_radius <= settings.cap_factor * step:
            break
        march = min(step, settings.shrink_limit * inner_radius)
        new = _advance_ring(ring, march, index, depth / scale, settings)
        depth += march
        if fin_zone > 0.0 and depth < fin_zone:
            passes = _fin_zone_passes(new, fin_height, settings)
            new = _smooth(new, passes, settings.position_weight)
        cuts = np.arange(len(ring), dtype=np.int64)
        radius = float(np.mean(np.linalg.norm(new - _polygon_centroid(new), axis=1)))
        if (
            march > settings.coarsen_ratio * float(np.mean(_edge_lengths(new)))
            and len(new) // 2 >= settings.min_ring_nodes
            and (radius >= settings.coarsen_min_radius * march)
        ):
            cuts = np.arange(0, len(new), 2, dtype=np.int64)
            weight = settings.coarsen_smoothing
            smoothed = (1.0 - weight) * new + 0.5 * weight * (
                np.roll(new, 1, axis=0) + np.roll(new, -1, axis=0)
            )
            new = smoothed[cuts]
        rings.append(new)
        cuts_per_ring.append(cuts)
        depths.append(depth)
        ring = new
        step = min(step * growth, core)
    else:
        raise RuntimeError(
            f"the inward march did not close after {settings.max_rings} rings; check the section and the level"
        )
    if switched:
        if settings.core_front_passes:
            rings[-1] = _smooth(
                rings[-1], settings.core_front_passes, settings.position_weight
            )
        rings[-1], cuts_per_ring[-1] = _trim_to_multiple_of_four(
            rings[-1], cuts_per_ring[-1]
        )
    offsets = np.concatenate(([0], np.cumsum([len(r) for r in rings]))).astype(np.int64)
    points = np.vstack(rings)
    cells: list[NDArray[np.int64]] = []
    for index in range(len(rings) - 1):
        outer = np.arange(offsets[index], offsets[index + 1], dtype=np.int64)
        inner = np.arange(offsets[index + 1], offsets[index + 2], dtype=np.int64)
        cells.extend(_strip_cells(outer, inner, cuts_per_ring[index]))
    core_info: dict[str, int] = {}
    if switched:
        front = rings[-1]
        block_points, block_cells, core_info = _core_block(
            front, min(core, float(np.mean(_edge_lengths(front)))), settings
        )
        first = int(offsets[-2])
        renumber = np.concatenate(
            [
                np.arange(first, first + len(front), dtype=np.int64),
                np.arange(
                    len(points),
                    len(points) + len(block_points) - len(front),
                    dtype=np.int64,
                ),
            ]
        )
        points = np.vstack([points, block_points[len(front) :]])
        cells.extend((renumber[quad] for quad in block_cells))
    else:
        cells.append(np.arange(offsets[-2], offsets[-1], dtype=np.int64))
    cell_offsets, cell_nodes = _flat_cells(cells)
    areas = _signed_areas_flat(points, cell_offsets, cell_nodes)
    if not np.all(areas > 0.0):
        bad = int(np.sum(areas <= 0.0))
        raise RuntimeError(
            f"the cross-section march folded: {bad} of {len(cells)} cells have a non-positive area (smallest {areas.min():.3e}).  Section {section!r} at level {level!r}."
        )
    return Mesh2D(
        points=points,
        cells=cells,
        wall_nodes=np.arange(len(wall_points), dtype=np.int64),
        wall_s=wall_s,
        level=resolved,
        cell_offsets=cell_offsets,
        cell_nodes=cell_nodes,
        ring_offsets=offsets,
        ring_depth=np.asarray(depths, dtype=float),
    )
