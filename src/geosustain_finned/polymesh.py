"""Compact OpenFOAM polyMesh reader and writer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from geosustain_finned.foamio import (
    _FOOTER,
    _write_list,
    foam_header,
    label_dtype,
    scalar_dtype,
)
from geosustain_finned.layers import CompactList, compact_from_lists

POLYMESH_FILES: tuple[str, ...] = ("points", "faces", "owner", "neighbour", "boundary")

_LIST_START = re.compile(b"\\s*(\\d+)\\s*\\(")

_ARCH = re.compile("label=(\\d+).*?scalar=(\\d+)")


@dataclass(frozen=True)
class Patch:
    """One entry of ``constant/polyMesh/boundary``."""

    name: str
    type: str
    n_faces: int
    start_face: int
    neighbour_patch: str | None = None
    transform: str | None = None
    separation: tuple[float, float, float] | None = None
    in_groups: str | None = None
    match_tolerance: float | None = None

    @property
    def faces(self) -> NDArray[np.int64]:
        """Face ids of this patch, in file order."""
        return np.arange(
            self.start_face, self.start_face + self.n_faces, dtype=np.int64
        )


@dataclass
class PolyMesh:
    """A polyMesh in memory: points, faces, owner/neighbour and the boundary patches."""

    points: NDArray[np.float64]
    faces: CompactList
    owner: NDArray[np.int64]
    neighbour: NDArray[np.int64]
    patches: tuple[Patch, ...]
    label_width: int = 32
    scalar_width: int = 64
    source: str | None = None
    notes: dict = field(default_factory=dict)

    @property
    def flat_points(self) -> NDArray[np.float64]:
        """The ``(n_points, 3)`` node array."""
        return self.points

    @property
    def n_points(self) -> int:
        """Number of nodes."""
        return int(self.points.shape[0])

    @property
    def n_faces(self) -> int:
        """Number of faces, internal and boundary."""
        return len(self.faces)

    @property
    def n_internal_faces(self) -> int:
        """Number of internal faces."""
        return int(len(self.neighbour))

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        if not len(self.owner):
            return 0
        return int(
            max(self.owner.max(), self.neighbour.max() if len(self.neighbour) else -1)
            + 1
        )

    def patch(self, name: str) -> Patch:
        """The patch of that name."""
        for patch in self.patches:
            if patch.name == name:
                return patch
        raise KeyError(
            f"no patch {name!r}; the mesh has {[p.name for p in self.patches]}"
        )


def _header(raw: bytes) -> tuple[dict[str, str], int]:
    """The ``FoamFile`` entries and the offset just past the header's closing brace."""
    start = raw.find(b"FoamFile")
    if start < 0:
        raise ValueError("not an OpenFOAM file: no FoamFile header")
    opening = raw.find(b"{", start)
    closing = raw.find(b"}", opening)
    entries: dict[str, str] = {}
    for line in raw[opening + 1 : closing].decode("utf-8", "replace").splitlines():
        text = line.strip().rstrip(";").strip()
        if not text:
            continue
        key, _, value = text.partition(" ")
        entries[key.strip()] = value.strip().strip('"')
    return (entries, closing + 1)


def _widths(entries: dict[str, str]) -> tuple[int, int]:
    """Label and scalar **bit** widths from the header's ``arch`` entry."""
    match = _ARCH.search(entries.get("arch", ""))
    if not match:
        return (32, 64)
    return (int(match.group(1)), int(match.group(2)))


def _list_bounds(raw: bytes, pos: int) -> tuple[int, int]:
    """``(count, offset just after the opening parenthesis)`` of the next list."""
    match = _LIST_START.search(raw, pos)
    if match is None:
        raise ValueError("no list found in the remainder of the file")
    return (int(match.group(1)), match.end())


def _ascii_span(raw: bytes, start: int) -> tuple[bytes, int]:
    """The text of an ASCII list body and the offset just past its closing parenthesis."""
    end = raw.find(b"\n)", start)
    if end < 0:
        end = raw.find(b")", start)
        if end < 0:
            raise ValueError("unterminated ASCII list")
        return (raw[start:end], end + 1)
    return (raw[start:end], end + 2)


def _read_scalars(path: Path) -> NDArray[np.float64]:
    """The ``points`` file, ASCII or binary, as ``(n, 3)``."""
    raw = path.read_bytes()
    entries, pos = _header(raw)
    _, scalar_bits = _widths(entries)
    count, pos = _list_bounds(raw, pos)
    if entries.get("format") == "binary":
        dtype = np.float64 if scalar_bits == 64 else np.float32
        values = np.frombuffer(raw, dtype=dtype, count=3 * count, offset=pos)
        return np.array(values, dtype=float).reshape(count, 3)
    body, _ = _ascii_span(raw, pos)
    flat = np.array(body.translate(None, b"()").split(), dtype=float)
    if flat.size != 3 * count:
        raise ValueError(f"{path}: {flat.size} coordinates for {count} points")
    return flat.reshape(count, 3)


def _read_labels(path: Path) -> NDArray[np.int64]:
    """A ``labelList`` file (``owner`` / ``neighbour``), ASCII or binary."""
    raw = path.read_bytes()
    entries, pos = _header(raw)
    label_bits, _ = _widths(entries)
    count, pos = _list_bounds(raw, pos)
    if entries.get("format") == "binary":
        dtype = np.int32 if label_bits == 32 else np.int64
        return np.array(
            np.frombuffer(raw, dtype=dtype, count=count, offset=pos), dtype=np.int64
        )
    body, _ = _ascii_span(raw, pos)
    return np.array(body.split(), dtype=np.int64)


def _read_faces(path: Path) -> CompactList:
    """The ``faces`` file: ``faceCompactList`` (offsets + values) or ``faceList``."""
    raw = path.read_bytes()
    entries, pos = _header(raw)
    label_bits, _ = _widths(entries)
    binary = entries.get("format") == "binary"
    dtype = np.int32 if label_bits == 32 else np.int64
    compact = "compact" in entries.get("class", "").lower()
    if compact:
        count, pos = _list_bounds(raw, pos)
        if binary:
            offsets = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
            pos += count * np.dtype(dtype).itemsize
            total, pos = _list_bounds(raw, pos)
            values = np.frombuffer(raw, dtype=dtype, count=total, offset=pos)
        else:
            body, after = _ascii_span(raw, pos)
            offsets = np.array(body.split(), dtype=np.int64)
            _, after = _list_bounds(raw, after)
            body, _ = _ascii_span(raw, after)
            values = np.array(body.split(), dtype=np.int64)
        return CompactList(
            np.array(offsets, dtype=np.int64), np.array(values, dtype=np.int64)
        )
    if binary:
        raise ValueError(
            f"{path}: a binary faceList is not a format this reader supports"
        )
    count, pos = _list_bounds(raw, pos)
    body, _ = _ascii_span(raw, pos)
    entries_list = [line for line in body.split(b"\n") if b"(" in line]
    if len(entries_list) != count:
        raise ValueError(
            f"{path}: {len(entries_list)} face lines for a declared {count}"
        )
    items = [
        np.array(line[line.index(b"(") + 1 : line.rindex(b")")].split(), dtype=np.int64)
        for line in entries_list
    ]
    return compact_from_lists(items)


def _read_boundary(path: Path) -> tuple[Patch, ...]:
    """The ``boundary`` file, with its cyclic patch declarations."""
    text = path.read_text(encoding="utf-8", errors="replace")
    body = text[text.find("}", text.find("FoamFile")) + 1 :]
    start = body.find("(")
    patches: list[Patch] = []
    index = start + 1
    while index < len(body):
        brace = body.find("{", index)
        if brace < 0:
            break
        label = body[index:brace].strip()
        name = label.splitlines()[-1].strip() if label else ""
        depth, end = (1, brace + 1)
        while depth and end < len(body):
            depth += (body[end] == "{") - (body[end] == "}")
            end += 1
        entries: dict[str, str] = {}
        for line in body[brace + 1 : end - 1].splitlines():
            item = line.strip().rstrip(";").strip()
            if not item:
                continue
            key, _, value = item.partition(" ")
            entries[key.strip()] = value.strip()
        separation = entries.get("separationVector")
        patches.append(
            Patch(
                name=name,
                type=entries.get("type", "patch"),
                n_faces=int(entries.get("nFaces", 0)),
                start_face=int(entries.get("startFace", 0)),
                neighbour_patch=entries.get("neighbourPatch"),
                transform=entries.get("transform"),
                separation=tuple((float(v) for v in separation.strip("()").split()))
                if separation
                else None,
                in_groups=entries.get("inGroups"),
                match_tolerance=float(entries["matchTolerance"])
                if "matchTolerance" in entries
                else None,
            )
        )
        index = end
    return tuple(patches)


def read_polymesh(case_dir: Path) -> PolyMesh:
    """Read ``<case_dir>/constant/polyMesh`` (ASCII or binary, arbitrary polyhedra)."""
    directory = Path(case_dir)
    if not (directory / "points").is_file():
        directory = directory / "constant" / "polyMesh"
    missing = [name for name in POLYMESH_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{directory}: polyMesh is incomplete, missing {missing}"
        )
    entries, _ = _header((directory / "points").read_bytes())
    label_bits, scalar_bits = _widths(entries)
    return PolyMesh(
        points=_read_scalars(directory / "points"),
        faces=_read_faces(directory / "faces"),
        owner=_read_labels(directory / "owner"),
        neighbour=_read_labels(directory / "neighbour"),
        patches=_read_boundary(directory / "boundary"),
        label_width=label_bits,
        scalar_width=scalar_bits,
        source=str(directory),
    )


def boundary_text(mesh: PolyMesh, *, label_bytes: int, scalar_bytes: int) -> str:
    """The ``boundary`` file, declaring a translational cyclic pair when one is set."""
    header = foam_header(
        "polyBoundaryMesh",
        "boundary",
        binary=False,
        label_bytes=label_bytes,
        scalar_bytes=scalar_bytes,
    )
    entries = []
    for patch in mesh.patches:
        body = [f"        type            {patch.type};"]
        if patch.in_groups:
            body.append(f"        inGroups        {patch.in_groups};")
        body += [
            f"        nFaces          {patch.n_faces};",
            f"        startFace       {patch.start_face};",
        ]
        if patch.neighbour_patch:
            body.append(f"        neighbourPatch  {patch.neighbour_patch};")
        if patch.match_tolerance is not None:
            body.append(f"        matchTolerance  {patch.match_tolerance!r};")
        if patch.transform and patch.separation is not None:
            triple = " ".join((repr(float(v)) for v in patch.separation))
            body.append(f"        transform       {patch.transform};")
            body.append(f"        separationVector ({triple});")
        elif patch.transform:
            raise ValueError(
                f"patch {patch.name!r} declares transform {patch.transform!r} with no separationVector; v2012 refuses that file outright"
            )
        entries.append(f"    {patch.name}\n    {{\n" + "\n".join(body) + "\n    }")
    return header + f"{len(mesh.patches)}\n(\n" + "\n".join(entries) + "\n)" + _FOOTER


def write_polymesh(mesh: PolyMesh, case_dir: Path, binary: bool = True) -> dict:
    """Write ``<case_dir>/constant/polyMesh`` and report the files and their sizes."""
    label = label_dtype()
    scalar = scalar_dtype()
    label_bytes, scalar_bytes = (np.dtype(label).itemsize, np.dtype(scalar).itemsize)
    directory = Path(case_dir) / "constant" / "polyMesh"
    directory.mkdir(parents=True, exist_ok=True)
    note = f"nPoints:{mesh.n_points}  nCells:{mesh.n_cells}  nFaces:{mesh.n_faces}  nInternalFaces:{mesh.n_internal_faces}"
    kwargs = dict(binary=binary, label_bytes=label_bytes, scalar_bytes=scalar_bytes)
    _write_list(
        directory / "points",
        foam_header("vectorField", "points", **kwargs),
        [(mesh.points.astype(scalar, copy=False), "(%.17g %.17g %.17g)")],
        binary,
    )
    if binary:
        _write_list(
            directory / "faces",
            foam_header("faceCompactList", "faces", **kwargs),
            [
                (mesh.faces.offsets.astype(label, copy=False), "%d"),
                (mesh.faces.values.astype(label, copy=False), "%d"),
            ],
            True,
        )
    else:
        with open(directory / "faces", "wb") as handle:
            handle.write(foam_header("faceList", "faces", **kwargs).encode())
            handle.write(f"{mesh.n_faces}\n(\n".encode())
            lines = [
                f"{len(face)}({' '.join(map(str, face.tolist()))})"
                for face in mesh.faces
            ]
            handle.write("\n".join(lines).encode())
            handle.write(b"\n)\n")
            handle.write(_FOOTER.encode())
    _write_list(
        directory / "owner",
        foam_header("labelList", "owner", note=note, **kwargs),
        [(mesh.owner.astype(label, copy=False), "%d")],
        binary,
    )
    _write_list(
        directory / "neighbour",
        foam_header("labelList", "neighbour", note=note, **kwargs),
        [(mesh.neighbour.astype(label, copy=False), "%d")],
        binary,
    )
    (directory / "boundary").write_text(
        boundary_text(mesh, label_bytes=label_bytes, scalar_bytes=scalar_bytes),
        encoding="utf-8",
    )
    sizes = {name: int((directory / name).stat().st_size) for name in POLYMESH_FILES}
    return {
        "path": str(Path(case_dir)),
        "files": sizes,
        "bytes": int(sum(sizes.values())),
        "label_width": 8 * label_bytes,
        "scalar_width": 8 * scalar_bytes,
        "binary": bool(binary),
    }
