"""Read OpenFOAM time series and write meshes, fields and dictionaries."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from geosustain_finned.layers import PATCH_NAMES, CompactList, Mesh3D

LABEL_DTYPES: dict[str, type] = {"32": np.int32, "64": np.int64}

SCALAR_DTYPES: dict[str, type] = {
    "DP": np.float64,
    "SP": np.float32,
    "SPDP": np.float32,
}

TEMPLATE_DIR = Path(__file__).with_name("templates")

_BANNER = "/*--------------------------------*- C++ -*----------------------------------*\\\n| =========                 |                                                 |\n| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n|  \\\\    /   O peration     | Version:  v2506                                 |\n|   \\\\  /    A nd           | Website:  www.openfoam.com                      |\n|    \\\\/     M anipulation  |                                                 |\n\\*---------------------------------------------------------------------------*/\n"

_SEPARATOR = (
    "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n"
)

_FOOTER = "\n\n// ************************************************************************* //\n"


def label_dtype(environ: Mapping[str, str] | None = None) -> type:
    """The label type of the OpenFOAM build named by ``WM_LABEL_SIZE``."""
    env = os.environ if environ is None else environ
    value = str(env.get("WM_LABEL_SIZE", "32")).strip()
    if value not in LABEL_DTYPES:
        raise ValueError(
            f"WM_LABEL_SIZE={value!r} names a label width this writer cannot honour; expected one of {sorted(LABEL_DTYPES)} bits"
        )
    return LABEL_DTYPES[value]


def scalar_dtype(environ: Mapping[str, str] | None = None) -> type:
    """The scalar type of the OpenFOAM build named by ``WM_PRECISION_OPTION``."""
    env = os.environ if environ is None else environ
    value = str(env.get("WM_PRECISION_OPTION", "DP")).strip()
    if value not in SCALAR_DTYPES:
        raise ValueError(
            f"WM_PRECISION_OPTION={value!r} names a scalar width this writer cannot honour; expected one of {sorted(SCALAR_DTYPES)}"
        )
    return SCALAR_DTYPES[value]


def foam_header(
    class_name: str,
    object_name: str,
    *,
    binary: bool,
    label_bytes: int = 4,
    scalar_bytes: int = 8,
    location: str = "constant/polyMesh",
    note: str | None = None,
) -> str:
    """The ``FoamFile`` header of one file, banner included."""
    lines = [
        "FoamFile",
        "{",
        "    version     2.0;",
        f"    format      {('binary' if binary else 'ascii')};",
        f'    arch        "LSB;label={8 * label_bytes};scalar={8 * scalar_bytes}";',
    ]
    if note is not None:
        lines.append(f'    note        "{note}";')
    lines += [
        f"    class       {class_name};",
        f'    location    "{location}";',
        f"    object      {object_name};",
        "}",
    ]
    return _BANNER + "\n".join(lines) + "\n" + _SEPARATOR + "\n"


def _write_list(
    path: Path, header: str, arrays: list[tuple[NDArray, str]], binary: bool
) -> None:
    """Write one file: header, then each ``(array, ascii_format)`` as an OpenFOAM list."""
    with open(path, "wb") as handle:
        handle.write(header.encode())
        for array, fmt in arrays:
            count = array.shape[0]
            handle.write(f"{count}\n(".encode())
            if binary:
                np.ascontiguousarray(array).tofile(handle)
                handle.write(b")\n")
            else:
                handle.write(b"\n")
                if count:
                    if array.ndim == 1:
                        text = "\n".join((fmt % value for value in array.tolist()))
                    else:
                        text = "\n".join((fmt % tuple(row) for row in array.tolist()))
                    handle.write(text.encode())
                    handle.write(b"\n")
                handle.write(b")\n")
        handle.write(_FOOTER.encode())


def _ascii_faces(faces: CompactList) -> str:
    """The ``faceList`` spelling ``n(a b c ...)``, one face per line."""
    offsets, values = (faces.offsets, faces.values)
    lines = []
    for i in range(len(faces)):
        nodes = values[offsets[i] : offsets[i + 1]].tolist()
        lines.append(f"{len(nodes)}({' '.join(map(str, nodes))})")
    return "\n".join(lines)


def boundary_text(mesh: Mesh3D, *, label_bytes: int, scalar_bytes: int) -> str:
    header = foam_header(
        "polyBoundaryMesh",
        "boundary",
        binary=False,
        label_bytes=label_bytes,
        scalar_bytes=scalar_bytes,
    )
    entries = []
    for name in PATCH_NAMES:
        ids = mesh.patches[name]
        start, count = (
            int(ids.min()) if len(ids) else mesh.n_internal_faces,
            int(len(ids)),
        )
        if name == "wall":
            body = ["        type            wall;", "        inGroups        1(wall);"]
        else:
            partner = "outlet" if name == "inlet" else "inlet"
            body = [
                "        type            cyclic;",
                "        inGroups        1(cyclic);",
                "        matchTolerance  0.0001;",
                f"        neighbourPatch  {partner};",
            ]
        body += [
            f"        nFaces          {count};",
            f"        startFace       {start};",
        ]
        entries.append(f"    {name}\n    {{\n" + "\n".join(body) + "\n    }")
    return header + f"{len(PATCH_NAMES)}\n(\n" + "\n".join(entries) + "\n)" + _FOOTER


def write_polymesh(mesh3d: Mesh3D, case_dir: Path, binary: bool = True) -> None:
    """Write ``<case_dir>/constant/polyMesh`` from a :class:`Mesh3D`."""
    label = label_dtype()
    scalar = scalar_dtype()
    label_bytes, scalar_bytes = (np.dtype(label).itemsize, np.dtype(scalar).itemsize)
    directory = Path(case_dir) / "constant" / "polyMesh"
    directory.mkdir(parents=True, exist_ok=True)
    n_points, n_cells = (mesh3d.n_points, mesh3d.n_cells)
    n_faces, n_internal = (mesh3d.n_faces, mesh3d.n_internal_faces)
    note = f"nPoints:{n_points}  nCells:{n_cells}  nFaces:{n_faces}  nInternalFaces:{n_internal}"
    kwargs = dict(binary=binary, label_bytes=label_bytes, scalar_bytes=scalar_bytes)
    points = mesh3d.flat_points.astype(scalar, copy=False)
    _write_list(
        directory / "points",
        foam_header("vectorField", "points", **kwargs),
        [(points, "(%.17g %.17g %.17g)")],
        binary,
    )
    if binary:
        _write_list(
            directory / "faces",
            foam_header("faceCompactList", "faces", **kwargs),
            [
                (mesh3d.faces.offsets.astype(label, copy=False), "%d"),
                (mesh3d.faces.values.astype(label, copy=False), "%d"),
            ],
            True,
        )
    else:
        header = foam_header("faceList", "faces", **kwargs)
        with open(directory / "faces", "wb") as handle:
            handle.write(header.encode())
            handle.write(f"{n_faces}\n(\n".encode())
            handle.write(_ascii_faces(mesh3d.faces).encode())
            handle.write(b"\n)\n")
            handle.write(_FOOTER.encode())
    _write_list(
        directory / "owner",
        foam_header("labelList", "owner", note=note, **kwargs),
        [(mesh3d.owner.astype(label, copy=False), "%d")],
        binary,
    )
    _write_list(
        directory / "neighbour",
        foam_header("labelList", "neighbour", note=note, **kwargs),
        [(mesh3d.neighbour.astype(label, copy=False), "%d")],
        binary,
    )
    (directory / "boundary").write_text(
        boundary_text(mesh3d, label_bytes=label_bytes, scalar_bytes=scalar_bytes),
        encoding="utf-8",
    )


def write_field(
    path: Path,
    name: str,
    *,
    dimensions: str,
    internal: NDArray | float | tuple[float, ...],
    boundary: Mapping[str, Mapping[str, str]],
) -> None:
    """Write one ``0/`` field in ASCII."""
    vector = (
        isinstance(internal, np.ndarray)
        and internal.ndim == 2
        or (isinstance(internal, tuple) and len(internal) == 3)
    )
    class_name = "volVectorField" if vector else "volScalarField"
    lines = [
        foam_header(class_name, name, binary=False, location="0"),
        f"dimensions      {dimensions};",
        "",
    ]
    with Path(path).open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
        if isinstance(internal, np.ndarray):
            kind = "vector" if vector else "scalar"
            fmt = "(%.17g %.17g %.17g)" if vector else "%.17g"
            handle.write(
                f"internalField   nonuniform List<{kind}>\n{len(internal)}\n(\n"
            )
            for first in range(0, len(internal), 65536):
                np.savetxt(handle, internal[first : first + 65536], fmt=fmt)
            handle.write(")\n;\n")
        elif isinstance(internal, tuple):
            triple = " ".join(f"{float(value):.17g}" for value in internal)
            handle.write(f"internalField   uniform ({triple});\n")
        else:
            handle.write(f"internalField   uniform {float(internal):.17g};\n")
        handle.write("\nboundaryField\n{\n")
        for patch, entry in boundary.items():
            handle.write(f"    {patch}\n    {{\n")
            for key, value in entry.items():
                handle.write(f"        {key:<15s} {value};\n")
            handle.write("    }\n")
        handle.write("}" + _FOOTER)


def render_template(name: str, mapping: Mapping[str, object]) -> str:
    path = TEMPLATE_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"no template {name!r} in {TEMPLATE_DIR}")
    return Template(path.read_text(encoding="utf-8")).substitute(
        {key: str(value) for key, value in mapping.items()}
    )


def foam_float(value: float) -> str:
    """The shortest exact decimal spelling of a float, for a dictionary entry."""
    return repr(float(value))


_NUMBER = "([-+]?(?:\\d+\\.?\\d*|\\.\\d+)(?:[eE][-+]?\\d+)?)"

_RE_LOG_LINE = re.compile(
    f"^(?:Time = {_NUMBER}|deltaT = {_NUMBER}|Courant Number mean: {_NUMBER} max: {_NUMBER}|Pressure gradient source: uncorrected Ubar = {_NUMBER}, pressure gradient = {_NUMBER})\\s*$",
    re.MULTILINE,
)

_RE_TUPLE = re.compile("\\(([^()]*)\\)")

FO_BULK_VELOCITY = "bulkVelocity"

FO_KINETIC_ENERGY = "kineticEnergy"

FO_FLUCTUATION = "fluctuationEnergy"

FO_WALL_FORCES = "wallForces"


def fo_name_bulk_temperature(prandtl: float) -> str:
    """Name of the mixing-cup temperature function object of one ``Pr``."""
    return f"bulkTemperature_{prandtl:g}"


def fo_name_wall_heat(prandtl: float) -> str:
    """Name of the wall heat-flow function object of one ``Pr``."""
    return f"wallHeat_{prandtl:g}"


def scalar_field_name(prandtl: float) -> str:
    return f"T_{prandtl:g}"


def parse_solver_log(lines: Iterable[str]) -> pd.DataFrame:
    """``t, dt, Co_max, a_x`` per time step, out of a ``pimpleFoam`` log."""
    rows: list[dict[str, float]] = []
    pending: dict[str, float] = {}
    current: dict[str, float] | None = None
    for line in lines:
        if not line.startswith(
            ("Time =", "deltaT =", "Courant Number mean:", "Pressure gradient source:")
        ):
            continue
        match = _RE_LOG_LINE.match(line)
        if match is None:
            continue
        time, delta, co_mean, co_max, ubar, gradient = match.groups()
        if time is not None:
            current = {"t": float(time), **pending}
            pending = {}
            rows.append(current)
        elif delta is not None:
            pending["dt"] = float(delta)
        elif co_max is not None:
            pending["Co_max"] = float(co_max)
        elif gradient is not None and current is not None:
            current["a_x"] = float(gradient)
            current["Ubar_uncorrected"] = float(ubar)
    frame = pd.DataFrame(rows, columns=["t", "dt", "Co_max", "a_x", "Ubar_uncorrected"])
    return frame.astype(float)


def read_function_object(
    case_dir: Path, name: str, pattern: str = "*.dat"
) -> pd.DataFrame:
    """The ``.dat`` output of one function object, all restarts concatenated, keyed by time."""
    root = Path(case_dir) / "postProcessing" / name
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} does not exist: did the run write function {name!r}?"
        )
    frames: list[pd.DataFrame] = []
    time_dirs = sorted(
        root.iterdir(), key=lambda p: float(p.name) if _is_number(p.name) else 0.0
    )
    for time_dir in time_dirs:
        for path in sorted(time_dir.glob(pattern)):
            frames.append(_parse_dat(path))
    if not frames:
        raise FileNotFoundError(f"{root} holds no {pattern} file")
    frame = pd.concat(frames, ignore_index=True)
    return frame.drop_duplicates(subset="t", keep="last").reset_index(drop=True)


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _parse_dat(path: Path) -> pd.DataFrame:
    """One function-object ``.dat`` file: ``# Time <names>`` header, whitespace columns."""
    names: list[str] = []
    rows: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            tokens = stripped.lstrip("#").split()
            if tokens and tokens[0] == "Time":
                names = tokens[1:]
            continue
        values: list[float] = []
        rest = stripped
        for tuple_match in _RE_TUPLE.finditer(stripped):
            rest = rest.replace(tuple_match.group(0), " ")
        head = rest.split()
        values.append(float(head[0]))
        tuples = _RE_TUPLE.findall(stripped)
        if tuples:
            for group in tuples:
                values.extend((float(token) for token in group.split()))
        else:
            values.extend((float(token) for token in head[1:]))
        rows.append(values)
    width = max((len(row) for row in rows), default=1)
    if len(names) == width - 1:
        columns = ["t", *names]
    elif len(names) == 1:
        columns = ["t", *(f"{names[0]}_{i}" for i in range(width - 1))]
    else:
        columns = ["t", *(f"value_{i}" for i in range(width - 1))]
    return pd.DataFrame(rows, columns=columns).astype(float)
