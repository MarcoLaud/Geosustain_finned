"""Assemble fitted wall collars, transition cells and stationary core cells."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from geosustain_finned.geometry import FinnedSection
from geosustain_finned.layers import CompactList
from geosustain_finned.polymesh import Patch, PolyMesh
from geosustain_finned.surface import WallSurface

TAGS = (
    "collar_bottom",
    "collar_top",
    "collar_side",
    "core_bottom",
    "core_top",
    "core_side",
    "band_bottom",
    "band_top",
    "band_P",
    "band_R",
    "band_S",
)

TAG = {name: index for index, name in enumerate(TAGS)}


class ConstructionError(RuntimeError):
    """A construction that cannot be completed as specified (a fold, an impossible layout)."""


@dataclass(frozen=True)
class Layout:
    """Everything the construction derives from the section, the level and the ratios."""

    level: dict
    pitch: float
    half_base: float
    half_top: float
    height: float
    flank_length: float
    mitre: float
    n_fin: int
    n_gap: int
    n_flank: int
    n_top: int
    n_wall: int
    q: int
    M: int
    delta: float
    dx: float
    half_length: float
    ring_origin: float
    first_cell: float
    growth: float
    coarsening_distance: float
    distances: tuple[float, ...]
    n_fine_rows: int
    collar_depth: float
    upper_eta: tuple[float, ...]
    band_thickness: float
    core_depth: float
    core_first_step: float
    core_cap: float
    core_growth: float
    kappa_max: float

    @property
    def K(self) -> int:
        """Number of blended upper rows."""
        return len(self.upper_eta) - 1

    @property
    def corner_columns(self) -> tuple[int, int, int, int]:
        """Local fine columns of ``base-, top-, top+, base+`` in one pitch."""
        g, f, t = (self.n_gap, self.n_flank, self.n_top)
        return (g, g + f, g + f + t, g + 2 * f + t)


def lattice_shift(station: int, M: int) -> int:
    """``phi(k)``: the lattice shift at station ``k`` (rising up to ``M``, then falling)."""
    k = int(station) % (2 * M)
    return k if k <= M else 2 * M - k


@dataclass(frozen=True)
class Section2D:
    """A 2-D mesh: node coordinates, CCW cells and the node ids of its prescribed boundaries."""

    coords: NDArray[np.float64]
    cells: tuple[NDArray[np.int64], ...]
    cell_ids: tuple[NDArray[np.int64], ...]
    n_cells: int
    info: dict = field(default_factory=dict)

    def polygons(self) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        """``(cell ids, node array)`` per size group."""
        return list(zip(self.cell_ids, self.cells, strict=True))


@dataclass
class FaceEntries:
    """Outward faces of every cell, one group per polygon size."""

    verts: dict[int, NDArray[np.int64]]
    cell: dict[int, NDArray[np.int64]]
    tag: dict[int, NDArray[np.int64]]
    detail: dict[int, NDArray[np.int64]]


@dataclass
class Build:
    """Station positions and the assembled polyhedral mesh."""

    x: NDArray[np.float64]
    mesh: PolyMesh


def station_x(layout: Layout, station) -> NDArray[np.float64]:
    """``x_k = (L/2) k / M``: an integer product then one division, exact at ``k = M``."""
    return layout.half_length * np.asarray(station, dtype=float) / layout.M


def _collar_points(
    wall: WallSurface, layout: Layout, collar: Section2D, x: float
) -> NDArray[np.float64]:
    """Physical collar nodes at station ``x``: the wall row is ``WallSurface.position``."""
    u, v = (collar.coords[:, 0], collar.coords[:, 1])
    s = u + wall.origin + float(wall.delta_s(x)[0])
    position, _, normal = wall.curve.frame(s)
    points = np.column_stack([np.full(len(u), x), position + v[:, None] * normal])
    wall_nodes = collar.info["wall_nodes"]
    points[wall_nodes] = wall.position(np.full(len(wall_nodes), x), u[wall_nodes])
    return points


def _prism_faces(
    nodes: NDArray[np.int64], bottom_base: int, top_base: int
) -> list[tuple[str, NDArray[np.int64], NDArray[np.int64]]]:
    """Outward faces of prisms over CCW 2-D cells: ``(tag suffix, verts, edge index)``."""
    n = nodes.shape[1]
    out = [
        ("bottom", bottom_base + nodes[:, ::-1], np.full(len(nodes), -1)),
        ("top", top_base + nodes, np.full(len(nodes), -1)),
    ]
    for edge in range(n):
        a, b = (nodes[:, edge], nodes[:, (edge + 1) % n])
        out.append(
            (
                "side",
                np.column_stack(
                    [bottom_base + a, bottom_base + b, top_base + b, top_base + a]
                ),
                np.full(len(nodes), edge),
            )
        )
    return out


def band_cell_faces(
    layout: Layout,
    phi_bottom: int,
    phi_top: int,
    bottom_base: int,
    top_base: int,
    ring_base: int,
    core_offset: int,
) -> dict:
    """Outward faces of the ``M`` band cells of one slab (``H`` rising or ``G`` falling)."""
    M = layout.M
    m = np.arange(M)
    rising = phi_top == phi_bottom + 1
    if not rising and phi_top != phi_bottom - 1:
        raise ConstructionError(
            f"a slab from phi {phi_bottom} to {phi_top} is neither rising nor falling by one lattice step"
        )

    def w_bottom(mm):
        return bottom_base + ring_base + np.mod(mm - phi_bottom, M)

    def w_top(mm):
        return top_base + ring_base + np.mod(mm - phi_top, M)

    def q_bottom(mm):
        return bottom_base + core_offset + np.mod(mm, M)

    def q_top(mm):
        return top_base + core_offset + np.mod(mm, M)

    def tri_a(w, qq, mm):
        return np.column_stack([w(mm), w(mm + 1), qq(mm)])

    def tri_b(w, qq, mm):
        return np.column_stack([w(mm + 1), qq(mm + 1), qq(mm)])

    faces: dict[str, list] = {
        "band_bottom": [],
        "band_top": [],
        "band_P": [],
        "band_R": [],
        "band_S": [],
    }
    if rising:
        faces["band_bottom"] += [
            (tri_a(w_bottom, q_bottom, m)[:, ::-1], m),
            (tri_b(w_bottom, q_bottom, m)[:, ::-1], m + M),
        ]
        faces["band_top"] += [
            (tri_b(w_top, q_top, m), m + M),
            (tri_a(w_top, q_top, m + 1), np.mod(m + 1, M)),
        ]
        collar_index = m - phi_bottom
        side_minus = np.column_stack([w_bottom(m), q_bottom(m), q_top(m), w_top(m + 1)])
        side_plus = np.column_stack(
            [w_bottom(m + 1), q_bottom(m + 1), q_top(m + 1), w_top(m + 2)]
        )
    else:
        faces["band_bottom"] += [
            (tri_b(w_bottom, q_bottom, m)[:, ::-1], m + M),
            (tri_a(w_bottom, q_bottom, m + 1)[:, ::-1], np.mod(m + 1, M)),
        ]
        faces["band_top"] += [
            (tri_a(w_top, q_top, m), m),
            (tri_b(w_top, q_top, m), m + M),
        ]
        collar_index = m + 1 - phi_bottom
        side_minus = np.column_stack([w_bottom(m + 1), q_bottom(m), q_top(m), w_top(m)])
        side_plus = np.column_stack(
            [w_bottom(m + 2), q_bottom(m + 1), q_top(m + 1), w_top(m + 1)]
        )
    j = np.mod(collar_index, M)
    collar_face = np.column_stack(
        [
            bottom_base + ring_base + j,
            bottom_base + ring_base + np.mod(j + 1, M),
            top_base + ring_base + np.mod(j + 1, M),
            top_base + ring_base + j,
        ]
    )
    faces["band_P"].append((collar_face, np.mod(collar_index, M)))
    core_face = np.column_stack([q_bottom(m), q_bottom(m + 1), q_top(m + 1), q_top(m)])
    faces["band_R"].append((core_face[:, ::-1], m))
    faces["band_S"] += [(side_minus[:, ::-1], m), (side_plus, np.mod(m + 1, M))]
    return faces


def generate_entries(
    layout: Layout,
    collar: Section2D,
    core: Section2D,
    phis,
) -> tuple[FaceEntries, dict]:
    """Outward faces of every cell of every slab, grouped by polygon size."""
    n_collar_nodes = len(collar.coords)
    n_station = n_collar_nodes + len(core.coords)
    ring_base = int(collar.info["ring_nodes"][0])
    M = layout.M
    n_slab = collar.n_cells + M + core.n_cells
    groups: dict[int, dict[str, list]] = {}

    def add(verts, cells, tag, detail):
        size = verts.shape[1]
        group = groups.setdefault(
            size, {"verts": [], "cell": [], "tag": [], "detail": []}
        )
        group["verts"].append(np.asarray(verts, dtype=np.int64))
        group["cell"].append(np.asarray(cells, dtype=np.int64))
        group["tag"].append(np.full(len(verts), TAG[tag], dtype=np.int64))
        group["detail"].append(np.asarray(detail, dtype=np.int64))

    for t in range(len(phis) - 1):
        bottom_base, top_base = (t * n_station, (t + 1) * n_station)
        cell_base = t * n_slab
        for ids, nodes in collar.polygons():
            for suffix, verts, edge in _prism_faces(nodes, bottom_base, top_base):
                detail = ids if suffix != "side" else ids * 8 + edge
                add(verts, cell_base + ids, f"collar_{suffix}", detail)
        for ids, nodes in core.polygons():
            for suffix, verts, edge in _prism_faces(
                nodes, bottom_base + n_collar_nodes, top_base + n_collar_nodes
            ):
                detail = ids if suffix != "side" else ids * 8 + edge
                add(
                    verts,
                    cell_base + collar.n_cells + M + ids,
                    f"core_{suffix}",
                    detail,
                )
        band = band_cell_faces(
            layout,
            int(phis[t]),
            int(phis[t + 1]),
            bottom_base,
            top_base,
            ring_base,
            n_collar_nodes,
        )
        cells = cell_base + collar.n_cells + np.arange(M)
        for tag, items in band.items():
            for verts, detail in items:
                add(verts, cells, tag, detail)
    entries = FaceEntries(
        verts={s: np.vstack(g["verts"]) for s, g in groups.items()},
        cell={s: np.concatenate(g["cell"]) for s, g in groups.items()},
        tag={s: np.concatenate(g["tag"]) for s, g in groups.items()},
        detail={s: np.concatenate(g["detail"]) for s, g in groups.items()},
    )
    return (
        entries,
        {
            "n_station_points": n_station,
            "n_slab_cells": n_slab,
            "ring_base": ring_base,
        },
    )


def match_faces(entries: FaceEntries) -> dict:
    """Pair outward faces by the identity of their point labels (no coordinate is compared)."""
    result: dict = {
        "sizes": {},
        "n_pairs": 0,
        "n_singles": 0,
        "n_overused": 0,
        "n_same_orientation": 0,
        "n_same_cell": 0,
    }
    for size, verts in entries.verts.items():
        keys = np.sort(verts, axis=1)
        order = np.lexsort(keys.T[::-1])
        ordered = keys[order]
        same = np.all(ordered[1:] == ordered[:-1], axis=1)
        starts = np.flatnonzero(np.concatenate([[True], ~same]))
        counts = np.diff(np.concatenate([starts, [len(order)]]))
        singles = order[starts[counts == 1]]
        first = order[starts[counts == 2]]
        second = order[starts[counts == 2] + 1]
        overused = [
            order[s : s + c]
            for s, c in zip(starts[counts > 2], counts[counts > 2], strict=True)
        ]
        a = verts[first]
        b_reversed = verts[second][:, ::-1]
        position = np.argmax(b_reversed == a[:, :1], axis=1)
        rotation = np.mod(position[:, None] + np.arange(size)[None, :], size)
        opposite = np.all(np.take_along_axis(b_reversed, rotation, axis=1) == a, axis=1)
        same_cell = entries.cell[size][first] == entries.cell[size][second]
        result["sizes"][size] = {
            "first": first,
            "second": second,
            "singles": singles,
            "overused": overused,
            "opposite": opposite,
            "same_cell": same_cell,
        }
        result["n_pairs"] += int(len(first))
        result["n_singles"] += int(len(singles))
        result["n_overused"] += int(sum((len(o) for o in overused)))
        result["n_same_orientation"] += int((~opposite).sum())
        result["n_same_cell"] += int(same_cell.sum())
    return result


def classify_singles(
    entries: FaceEntries,
    matching: dict,
    *,
    n_station: int,
    n_slab: int,
    n_slabs: int,
    wall_nodes: NDArray[np.int64],
) -> dict:
    """Unpaired faces: wall (a collar side face on wall nodes), bottom cap, top cap, or unmatched."""
    wall_set = np.zeros(n_station, dtype=bool)
    wall_set[wall_nodes] = True
    out: dict = {"wall": {}, "bottom": {}, "top": {}, "unmatched": {}}
    for size, info in matching["sizes"].items():
        rows = info["singles"]
        tags = entries.tag[size][rows]
        slabs = entries.cell[size][rows] // n_slab
        local_nodes = np.mod(entries.verts[size][rows], n_station)
        on_wall = np.all(wall_set[local_nodes], axis=1)
        is_wall = (tags == TAG["collar_side"]) & on_wall
        bottom_tags = np.isin(
            tags, [TAG["collar_bottom"], TAG["core_bottom"], TAG["band_bottom"]]
        )
        top_tags = np.isin(tags, [TAG["collar_top"], TAG["core_top"], TAG["band_top"]])
        is_bottom = bottom_tags & (slabs == 0)
        is_top = top_tags & (slabs == n_slabs - 1)
        unmatched = ~(is_wall | is_bottom | is_top)
        out["wall"][size] = rows[is_wall]
        out["bottom"][size] = rows[is_bottom]
        out["top"][size] = rows[is_top]
        out["unmatched"][size] = rows[unmatched]
    out["counts"] = {
        name: int(sum((len(v) for v in out[name].values())))
        for name in ("wall", "bottom", "top", "unmatched")
    }
    return out


def _compact(
    verts_blocks: list[NDArray[np.int64]],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """``(sizes, values)`` of a list of ``(n_i, size_i)`` blocks, concatenated in order."""
    sizes = np.concatenate(
        [np.full(len(block), block.shape[1], dtype=np.int64) for block in verts_blocks]
    )
    values = np.concatenate([block.ravel() for block in verts_blocks])
    return (sizes, values)


def _reorder_compact(sizes, values, order) -> CompactList:
    """A :class:`CompactList` of the faces ``order`` taken from ``(sizes, values)``."""
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    new_sizes = sizes[order]
    new_offsets = np.concatenate([[0], np.cumsum(new_sizes)]).astype(np.int64)
    index = np.repeat(offsets[:-1][order] - new_offsets[:-1], new_sizes) + np.arange(
        int(new_offsets[-1])
    )
    return CompactList(new_offsets, values[index])


def assemble(
    layout: Layout,
    collar: Section2D,
    core: Section2D,
    section: FinnedSection,
    stations,
    *,
    bottom: str = "inlet",
    top: str = "outlet",
) -> Build:
    """Points, matched faces and the polyMesh of the slabs between ``stations``."""
    wall = WallSurface(section)
    stations = np.asarray(stations, dtype=np.int64)
    phis = np.array([lattice_shift(k, layout.M) for k in stations], dtype=np.int64)
    entries, meta = generate_entries(layout, collar, core, phis)
    n_station = meta["n_station_points"]
    n_slab = meta["n_slab_cells"]
    n_slabs = len(stations) - 1
    x = station_x(layout, stations)
    points = np.vstack(
        [
            np.vstack(
                [
                    _collar_points(wall, layout, collar, float(value)),
                    np.column_stack(
                        [np.full(len(core.coords), float(value)), core.coords]
                    ),
                ]
            )
            for value in x
        ]
    )
    matching = match_faces(entries)
    singles = classify_singles(
        entries,
        matching,
        n_station=n_station,
        n_slab=n_slab,
        n_slabs=n_slabs,
        wall_nodes=collar.info["wall_nodes"],
    )
    matching["singles"] = singles
    problems = []
    if matching["n_overused"]:
        problems.append(
            f"{matching['n_overused']} face entries share a label set with two others"
        )
    if matching["n_same_orientation"]:
        problems.append(
            f"{matching['n_same_orientation']} matched faces have the same orientation"
        )
    if matching["n_same_cell"]:
        problems.append(f"{matching['n_same_cell']} matched faces lie inside one cell")
    if singles["counts"]["unmatched"]:
        problems.append(
            f"{singles['counts']['unmatched']} faces are unmatched interfaces"
        )
    if problems:
        raise ConstructionError("; ".join(problems))
    internal_blocks, internal_owner, internal_neighbour = [], [], []
    for size, info in matching["sizes"].items():
        first, second = (info["first"], info["second"])
        ca, cb = (entries.cell[size][first], entries.cell[size][second])
        owner_first = ca < cb
        rows_owner = np.where(owner_first, first, second)
        rows_neighbour = np.where(owner_first, second, first)
        internal_blocks.append(entries.verts[size][rows_owner])
        internal_owner.append(entries.cell[size][rows_owner])
        internal_neighbour.append(entries.cell[size][rows_neighbour])
    sizes, values = _compact(internal_blocks)
    owner = np.concatenate(internal_owner)
    neighbour = np.concatenate(internal_neighbour)
    order = np.lexsort((neighbour, owner))
    faces_internal = _reorder_compact(sizes, values, order)
    owner, neighbour = owner[order], neighbour[order]
    boundary_lists = []
    patches = []
    start = len(owner)
    for name, key, kind in (
        ("wall", "wall", "wall"),
        (bottom, "bottom", "patch"),
        (top, "top", "patch"),
    ):
        blocks = [
            entries.verts[size][rows]
            for size, rows in singles[key].items()
            if len(rows)
        ]
        cells = [
            entries.cell[size][rows] for size, rows in singles[key].items() if len(rows)
        ]
        bdet = [
            entries.detail[size][rows]
            for size, rows in singles[key].items()
            if len(rows)
        ]
        if blocks:
            bsizes, bvalues = _compact(blocks)
            bcells = np.concatenate(cells)
            border = np.lexsort((np.concatenate(bdet), bcells))
            boundary_lists.append(
                (
                    bsizes,
                    bvalues,
                    border,
                    bcells[border],
                )
            )
            count = len(bcells)
        else:
            count = 0
        patches.append(Patch(name, kind, count, start, in_groups=f"1({kind})"))
        start += count
    all_offsets = [faces_internal.offsets]
    all_values = [faces_internal.values]
    all_owner = [owner]
    running = int(faces_internal.offsets[-1])
    for bsizes, bvalues, border, bcells in boundary_lists:
        compact = _reorder_compact(bsizes, bvalues, border)
        all_offsets.append(compact.offsets[1:] + running)
        all_values.append(compact.values)
        running += int(compact.offsets[-1])
        all_owner.append(bcells)
    faces = CompactList(
        np.concatenate(all_offsets).astype(np.int64),
        np.concatenate(all_values).astype(np.int64),
    )
    mesh = PolyMesh(
        points=points,
        faces=faces,
        owner=np.concatenate(all_owner),
        neighbour=neighbour,
        patches=tuple(patches),
        notes={"construction": "collar_band_core", "stations": stations.tolist()},
    )
    return Build(x=x, mesh=mesh)
