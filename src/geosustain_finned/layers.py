"""Axial layers, polyhedral connectivity and finite-volume geometry."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from geosustain_finned.geometry import TWO_PI, FinnedSection
from geosustain_finned.section_mesh import Mesh2D

PATCH_NAMES: tuple[str, ...] = ("wall", "inlet", "outlet")


@dataclass(frozen=True)
class CompactList:
    """A sequence of integer lists stored as ``offsets`` and one flat ``values`` array."""

    offsets: NDArray[np.int64]
    values: NDArray[np.int64]

    def __post_init__(self) -> None:
        if self.offsets.ndim != 1 or self.values.ndim != 1:
            raise ValueError("CompactList needs one-dimensional offsets and values")
        if len(self.offsets) == 0 or int(self.offsets[-1]) != len(self.values):
            raise ValueError("CompactList offsets do not span the values")

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, index: int) -> NDArray[np.int64]:
        i = int(index)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(index)
        return self.values[self.offsets[i] : self.offsets[i + 1]]

    def __iter__(self) -> Iterator[NDArray[np.int64]]:
        offsets, values = (self.offsets, self.values)
        for i in range(len(self)):
            yield values[offsets[i] : offsets[i + 1]]

    @property
    def sizes(self) -> NDArray[np.int64]:
        """Number of entries of every item."""
        return np.diff(self.offsets)


def compact_from_lists(items) -> CompactList:
    """Build a :class:`CompactList` from any sequence of integer sequences."""
    arrays = [np.asarray(item, dtype=np.int64).ravel() for item in items]
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    if arrays:
        offsets[1:] = np.cumsum([len(a) for a in arrays])
        values = np.concatenate(arrays)
    else:
        values = np.zeros(0, dtype=np.int64)
    return CompactList(offsets, values)


class LayerCells:
    def __init__(self, cells2d: CompactList, n_points2d: int, n_layers: int) -> None:
        self._cells = cells2d
        self._n = int(n_points2d)
        self._n_layers = int(n_layers)

    def __len__(self) -> int:
        return len(self._cells) * self._n_layers

    def __getitem__(self, index: int) -> NDArray[np.int64]:
        i = int(index)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(index)
        layer, cell = divmod(i, len(self._cells))
        polygon = self._cells[cell]
        return np.concatenate(
            [polygon + layer * self._n, polygon + (layer + 1) * self._n]
        )

    def __iter__(self) -> Iterator[NDArray[np.int64]]:
        for i in range(len(self)):
            yield self[i]


@dataclass
class Mesh3D:
    points: NDArray[np.float64]
    faces: CompactList
    owner: NDArray[np.int64]
    neighbour: NDArray[np.int64]
    patches: dict[str, NDArray[np.int64]]
    cells: LayerCells
    n_layers: int
    length: float
    dx: float
    plane_theta: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))

    @property
    def n_points(self) -> int:
        """Number of nodes."""
        return int(self.points.shape[0] * self.points.shape[1])

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return len(self.cells)

    @property
    def n_faces(self) -> int:
        """Number of faces, internal and boundary."""
        return len(self.faces)

    @property
    def n_internal_faces(self) -> int:
        """Number of internal faces."""
        return len(self.neighbour)

    @property
    def flat_points(self) -> NDArray[np.float64]:
        """The ``(n_points, 3)`` view of :attr:`points`."""
        return self.points.reshape(-1, 3)


def rotate_points(points: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    """Rotate ``(y, z)`` points counter-clockwise by ``angle`` about the origin."""
    cos_a, sin_a = (np.cos(angle), np.sin(angle))
    y, z = (points[:, 0], points[:, 1])
    return np.column_stack([cos_a * y - sin_a * z, sin_a * y + cos_a * z])


def layer_transform(
    mesh2d: Mesh2D, section: FinnedSection, theta: float
) -> NDArray[np.float64]:
    """Node positions of the section at a station whose twist angle is ``theta``."""
    points = np.asarray(mesh2d.points, dtype=float)
    theta = float(theta)
    if section.n_fin == 0 or theta == 0.0:
        return points.copy()
    if section.curve.base == "circle":
        return rotate_points(points, theta)
    raise ValueError("Use the fitted collar mesh for fins on a fixed ellipse.")


@dataclass(frozen=True)
class _Pattern:
    """The face pattern of one layer, in the order the faces are emitted."""

    kind: NDArray[np.int64]
    owner: NDArray[np.int64]
    neighbour: NDArray[np.int64]
    sizes: NDArray[np.int64]
    node: NDArray[np.int64]
    plane: NDArray[np.int64]
    wall_a: NDArray[np.int64]
    wall_b: NDArray[np.int64]
    wall_cell: NDArray[np.int64]
    cells: CompactList


def _cells_of(mesh2d: Mesh2D) -> CompactList:
    """The 2-D cells as a :class:`CompactList`, from the flat arrays when the mesher left them."""
    offsets = np.asarray(mesh2d.cell_offsets, dtype=np.int64)
    if len(offsets) == len(mesh2d.cells) + 1 and len(mesh2d.cells) > 0:
        return CompactList(offsets, np.asarray(mesh2d.cell_nodes, dtype=np.int64))
    return compact_from_lists(mesh2d.cells)


def _layer_pattern(cells: CompactList, n_points: int) -> _Pattern:
    """Derive the per-layer face pattern from the 2-D cells."""
    offsets, nodes = (cells.offsets, cells.values)
    sizes = cells.sizes
    n_cells = len(cells)
    if n_cells == 0:
        raise ValueError("cannot extrude a section with no cells")
    cell_of = np.repeat(np.arange(n_cells, dtype=np.int64), sizes)
    starts = np.repeat(offsets[:-1], sizes)
    local = np.arange(len(nodes), dtype=np.int64) - starts
    following = starts + (local + 1) % sizes[cell_of]
    edge_a, edge_b = (nodes, nodes[following])
    key = np.minimum(edge_a, edge_b) * np.int64(n_points) + np.maximum(edge_a, edge_b)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    same = sorted_key[1:] == sorted_key[:-1]
    if np.any(same[1:] & same[:-1]):
        raise ValueError(
            "a 2-D edge is shared by three cells; the section is not a manifold"
        )
    pair = np.flatnonzero(same)
    first, second = (order[pair], order[pair + 1])
    cell_first, cell_second = (cell_of[first], cell_of[second])
    swap = cell_first > cell_second
    lo = np.where(swap, cell_second, cell_first)
    hi = np.where(swap, cell_first, cell_second)
    lo_instance = np.where(swap, second, first)
    side_a, side_b = (edge_a[lo_instance], edge_b[lo_instance])
    if np.any(lo == hi):
        raise ValueError("a 2-D cell shares an edge with itself")
    paired = np.zeros(len(nodes), dtype=bool)
    paired[first] = True
    paired[second] = True
    wall = np.flatnonzero(~paired)
    n_side = len(lo)
    owner = np.concatenate([lo, np.arange(n_cells, dtype=np.int64)])
    rank = np.concatenate([hi, np.full(n_cells, n_cells, dtype=np.int64)])
    kind = np.concatenate(
        [np.zeros(n_side, dtype=np.int64), np.ones(n_cells, dtype=np.int64)]
    )
    neighbour = np.concatenate([hi, np.arange(n_cells, dtype=np.int64)])
    emit = np.lexsort((rank, owner))
    owner, neighbour, kind = (owner[emit], neighbour[emit], kind[emit])
    face_sizes = np.where(kind == 0, 4, sizes[np.where(kind == 0, 0, neighbour)])
    side_positions = emit[kind == 0]
    a_emit = side_a[side_positions]
    b_emit = side_b[side_positions]
    side_template = np.column_stack([a_emit, b_emit, b_emit, a_emit]).ravel()
    side_plane = np.tile(np.array([0, 0, 1, 1], dtype=np.int64), len(a_emit))
    face_offsets = np.zeros(len(kind) + 1, dtype=np.int64)
    face_offsets[1:] = np.cumsum(face_sizes)
    node = np.empty(int(face_offsets[-1]), dtype=np.int64)
    plane = np.empty_like(node)
    is_side = kind == 0
    side_slots = (
        face_offsets[:-1][is_side][:, None] + np.arange(4, dtype=np.int64)[None, :]
    ).ravel()
    node[side_slots] = side_template
    plane[side_slots] = side_plane
    axial_cells = neighbour[~is_side]
    axial_starts = np.repeat(face_offsets[:-1][~is_side], sizes[axial_cells])
    axial_local = np.arange(int(sizes[axial_cells].sum()), dtype=np.int64) - np.repeat(
        np.cumsum(sizes[axial_cells]) - sizes[axial_cells], sizes[axial_cells]
    )
    axial_slots = axial_starts + axial_local
    node[axial_slots] = nodes[
        np.repeat(offsets[axial_cells], sizes[axial_cells]) + axial_local
    ]
    plane[axial_slots] = 1
    return _Pattern(
        kind=kind,
        owner=owner,
        neighbour=neighbour,
        sizes=face_sizes,
        node=node,
        plane=plane,
        wall_a=edge_a[wall],
        wall_b=edge_b[wall],
        wall_cell=cell_of[wall],
        cells=cells,
    )


def extrude(mesh2d: Mesh2D, section: FinnedSection, n_layers: int) -> Mesh3D:
    """Extrude ``mesh2d`` into ``n_layers`` layers along ``x`` following ``section``'s twist."""
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if section.twist == "continuous" and section.n_fin > 0:
        turns = section.twist_angle / TWO_PI
        if abs(turns - round(turns)) > 1e-12:
            raise ValueError(
                "A layered continuous helix must close after a whole revolution."
            )
    points2d = np.asarray(mesh2d.points, dtype=float)
    n_points = len(points2d)
    cells = _cells_of(mesh2d)
    n_cells2d = len(cells)
    pattern = _layer_pattern(cells, n_points)
    length = float(section.L)
    dx = length / n_layers
    points = np.empty((n_layers + 1, n_points, 3), dtype=float)
    plane_theta = np.empty(n_layers + 1, dtype=float)
    for k in range(n_layers + 1):
        x = k * dx
        theta = section.theta(x)
        plane_theta[k] = theta
        points[k, :, 0] = x
        points[k, :, 1:] = layer_transform(mesh2d, section, theta)
    kind, sizes = (pattern.kind, pattern.sizes)
    is_axial = kind == 1
    per_layer = len(kind)
    per_layer_nodes = int(pattern.node.size)
    axial_faces = int(is_axial.sum())
    axial_nodes = int(sizes[is_axial].sum())
    n_internal = n_layers * per_layer - axial_faces
    n_internal_nodes = n_layers * per_layer_nodes - axial_nodes
    n_wall = len(pattern.wall_a)
    n_boundary = n_layers * n_wall + 2 * n_cells2d
    n_faces = n_internal + n_boundary
    boundary_nodes = n_layers * n_wall * 4 + 2 * int(cells.sizes.sum())
    face_sizes = np.empty(n_faces, dtype=np.int64)
    values = np.empty(n_internal_nodes + boundary_nodes, dtype=np.int64)
    owner = np.empty(n_faces, dtype=np.int64)
    neighbour = np.empty(n_internal, dtype=np.int64)
    neighbour_offset = np.where(is_axial, n_cells2d, 0)
    keep = ~is_axial
    face_at = 0
    node_at = 0
    for j in range(n_layers):
        last = j == n_layers - 1
        select = keep if last else slice(None)
        count = int(keep.sum()) if last else per_layer
        face_sizes[face_at : face_at + count] = sizes[select]
        owner[face_at : face_at + count] = pattern.owner[select] + j * n_cells2d
        neighbour[face_at : face_at + count] = (
            pattern.neighbour[select] + neighbour_offset[select] + j * n_cells2d
        )
        if last:
            node_select = np.repeat(keep, sizes)
            block = (pattern.node + (j + pattern.plane) * n_points)[node_select]
        else:
            block = pattern.node + (j + pattern.plane) * n_points
        values[node_at : node_at + block.size] = block
        face_at += count
        node_at += block.size
    assert face_at == n_internal and node_at == n_internal_nodes
    patches: dict[str, NDArray[np.int64]] = {}
    wall_start = face_at
    for j in range(n_layers):
        a = pattern.wall_a + j * n_points
        b = pattern.wall_b + j * n_points
        block = np.column_stack([a, b, b + n_points, a + n_points]).ravel()
        values[node_at : node_at + block.size] = block
        face_sizes[face_at : face_at + n_wall] = 4
        owner[face_at : face_at + n_wall] = pattern.wall_cell + j * n_cells2d
        face_at += n_wall
        node_at += block.size
    patches["wall"] = np.arange(wall_start, face_at, dtype=np.int64)
    cell_sizes = cells.sizes
    cell_local = np.arange(int(cell_sizes.sum()), dtype=np.int64) - np.repeat(
        cells.offsets[:-1], cell_sizes
    )
    cell_id = np.repeat(np.arange(n_cells2d, dtype=np.int64), cell_sizes)
    reversed_local = (cell_sizes[cell_id] - cell_local) % cell_sizes[cell_id]
    inlet_nodes = cells.values[cells.offsets[cell_id] + reversed_local]
    inlet_start = face_at
    values[node_at : node_at + inlet_nodes.size] = inlet_nodes
    face_sizes[face_at : face_at + n_cells2d] = cell_sizes
    owner[face_at : face_at + n_cells2d] = np.arange(n_cells2d, dtype=np.int64)
    face_at += n_cells2d
    node_at += inlet_nodes.size
    patches["inlet"] = np.arange(inlet_start, face_at, dtype=np.int64)
    outlet_start = face_at
    values[node_at : node_at + cells.values.size] = cells.values + n_layers * n_points
    face_sizes[face_at : face_at + n_cells2d] = cell_sizes
    owner[face_at : face_at + n_cells2d] = (
        np.arange(n_cells2d, dtype=np.int64) + (n_layers - 1) * n_cells2d
    )
    face_at += n_cells2d
    node_at += cells.values.size
    patches["outlet"] = np.arange(outlet_start, face_at, dtype=np.int64)
    assert face_at == n_faces and node_at == len(values)
    offsets = np.zeros(n_faces + 1, dtype=np.int64)
    np.cumsum(face_sizes, out=offsets[1:])
    faces = CompactList(offsets, values)
    n_cells = n_layers * n_cells2d
    internal_owner = owner[:n_internal]
    if np.any(internal_owner >= neighbour):
        raise RuntimeError("extrude produced an internal face with owner >= neighbour")
    keys = internal_owner * np.int64(n_cells) + neighbour
    if np.any(np.diff(keys) <= 0):
        raise RuntimeError(
            "extrude produced internal faces out of upper-triangular order"
        )
    return Mesh3D(
        points=points,
        faces=faces,
        owner=owner,
        neighbour=neighbour,
        patches=patches,
        cells=LayerCells(cells, n_points, n_layers),
        n_layers=n_layers,
        length=length,
        dx=dx,
        plane_theta=plane_theta,
    )


FACE_BLOCK = 1000000


def _face_blocks(
    faces: CompactList, ids: NDArray[np.int64] | None = None
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]]:
    """``(positions, face ids, (m, k) node block)`` per size, in blocks of :data:`FACE_BLOCK`."""
    selected = np.arange(len(faces), dtype=np.int64) if ids is None else np.asarray(ids)
    sizes = faces.sizes[selected]
    for size in np.unique(sizes):
        where = np.flatnonzero(sizes == size)
        for start in range(0, len(where), FACE_BLOCK):
            positions = where[start : start + FACE_BLOCK]
            face_ids = selected[positions]
            nodes = faces.values[
                faces.offsets[face_ids][:, None] + np.arange(int(size))[None, :]
            ]
            yield (positions, face_ids, nodes)


def _fan(
    coordinates: NDArray[np.float64], nodes: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Centres and area vectors of one block of equal-size faces."""
    vertices = coordinates[nodes]
    if nodes.shape[1] == 3:
        return (
            vertices.mean(axis=1),
            0.5
            * np.cross(
                vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
            ),
        )
    estimate = vertices.mean(axis=1)
    following = np.roll(vertices, -1, axis=1)
    normals = np.cross(following - vertices, estimate[:, None, :] - vertices)
    magnitude = np.linalg.norm(normals, axis=2)
    total = magnitude.sum(axis=1)
    weighted = (
        (vertices + following + estimate[:, None, :]) * magnitude[:, :, None]
    ).sum(axis=1)
    degenerate = total < 1e-300
    scale = (3.0 * np.where(degenerate, 1.0, total))[:, None]
    return (
        np.where(degenerate[:, None], estimate, weighted / scale),
        0.5 * normals.sum(axis=1),
    )


def cell_centres_and_volumes(
    mesh: Mesh3D,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Cell centres and volumes by OpenFOAM's pyramid decomposition."""
    coordinates = mesh.flat_points
    n_cells = mesh.n_cells
    n_internal = mesh.n_internal_faces
    owner, neighbour = (mesh.owner, mesh.neighbour)
    count = np.bincount(owner, minlength=n_cells) + np.bincount(
        neighbour, minlength=n_cells
    )
    estimate = np.zeros((n_cells, 3), dtype=float)
    for _, face_ids, nodes in _face_blocks(mesh.faces):
        centres, _ = _fan(coordinates, nodes)
        own = owner[face_ids]
        internal = face_ids < n_internal
        nei = neighbour[face_ids[internal]]
        for i in range(3):
            estimate[:, i] += np.bincount(own, weights=centres[:, i], minlength=n_cells)
            estimate[:, i] += np.bincount(
                nei, weights=centres[internal, i], minlength=n_cells
            )
    estimate /= count[:, None]
    volume = np.zeros(n_cells, dtype=float)
    weighted = np.zeros((n_cells, 3), dtype=float)
    for _, face_ids, nodes in _face_blocks(mesh.faces):
        centres, areas = _fan(coordinates, nodes)
        own = owner[face_ids]
        pyramid = np.einsum("ij,ij->i", areas, centres - estimate[own])
        volume += np.bincount(own, weights=pyramid, minlength=n_cells)
        apex = 0.75 * centres + 0.25 * estimate[own]
        for i in range(3):
            weighted[:, i] += np.bincount(
                own, weights=pyramid * apex[:, i], minlength=n_cells
            )
        internal = face_ids < n_internal
        if internal.any():
            nei = neighbour[face_ids[internal]]
            pyramid = np.einsum(
                "ij,ij->i", areas[internal], estimate[nei] - centres[internal]
            )
            volume += np.bincount(nei, weights=pyramid, minlength=n_cells)
            apex = 0.75 * centres[internal] + 0.25 * estimate[nei]
            for i in range(3):
                weighted[:, i] += np.bincount(
                    nei, weights=pyramid * apex[:, i], minlength=n_cells
                )
    cell_centre = weighted / np.where(np.abs(volume) < 1e-300, 1.0, volume)[:, None]
    return (cell_centre, volume / 3.0)
