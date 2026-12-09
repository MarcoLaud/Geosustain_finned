"""Translational periodic face pairing."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

CAP_ROTATION = 1

CYCLIC_MATCH_TOLERANCE = 0.0001


def full_period_stations(layout) -> NDArray[np.int64]:
    """Every consecutive station index ``0 … 2M`` of the whole period, both endpoints included."""
    lattice = int(layout.M)
    if lattice < 1:
        raise ValueError(f"M={lattice} is not a lattice, so it has no period to span")
    return np.arange(0, 2 * lattice + 1, dtype=np.int64)


def _block(
    offsets: NDArray[np.int64], patch
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """One patch's flat face-vertex block: ``(positions, j, loop length, loop start)``."""
    start, count = (int(patch.start_face), int(patch.n_faces))
    bounds = np.asarray(offsets[start : start + count + 1], dtype=np.int64)
    positions = np.arange(int(bounds[0]), int(bounds[-1]), dtype=np.int64)
    lengths = np.diff(bounds)
    base = np.repeat(bounds[:-1], lengths)
    return (positions, positions - base, np.repeat(lengths, lengths), base)


def cyclic_cap_pairing(
    mesh, translation, *, inlet: str = "inlet", outlet: str = "outlet", tol: float = 0.0
) -> dict[str, Any]:
    """Pair the two end caps vertex for vertex under the axial translation."""
    if inlet == outlet:
        raise ValueError(
            f"inlet and outlet are both {inlet!r}: a patch is not its own cyclic partner"
        )
    first, second = (mesh.patch(inlet), mesh.patch(outlet))
    if int(first.n_faces) != int(second.n_faces):
        raise ValueError(
            f"{inlet!r} has {int(first.n_faces)} faces and {outlet!r} has {int(second.n_faces)}: a translational cyclic pair is one-to-one, and unequal patches cannot be paired"
        )
    n_faces = int(first.n_faces)
    if n_faces == 0:
        raise ValueError(
            f"{inlet!r} and {outlet!r} are both empty: two empty end patches pair vacuously and would report a coupling nobody has to satisfy"
        )
    translation = np.array(translation, dtype=float).reshape(3)
    offsets = np.asarray(mesh.faces.offsets, dtype=np.int64)
    values = np.asarray(mesh.faces.values, dtype=np.int64)
    pos_in, j_in, len_in, base_in = _block(offsets, first)
    pos_out, j_out, len_out, base_out = _block(offsets, second)
    if len(pos_in) != len(pos_out) or not np.array_equal(len_in, len_out):
        raise ValueError(
            f"{inlet!r} and {outlet!r} have {n_faces} faces each but their loop lengths differ face for face, so no rotation can make their vertices correspond"
        )
    rolled = np.array(values, dtype=np.int64, copy=True)
    rolled[pos_out] = values[base_out + (j_out - CAP_ROTATION) % len_out]
    patches = []
    for patch in mesh.patches:
        if patch.name == inlet:
            patches.append(
                replace(
                    patch,
                    type="cyclic",
                    neighbour_patch=outlet,
                    transform="translational",
                    separation=tuple((float(v) for v in translation)),
                    in_groups="1(cyclic)",
                    match_tolerance=CYCLIC_MATCH_TOLERANCE,
                )
            )
        elif patch.name == outlet:
            patches.append(
                replace(
                    patch,
                    type="cyclic",
                    neighbour_patch=inlet,
                    transform="translational",
                    separation=tuple((float(-v) + 0.0 for v in translation)),
                    in_groups="1(cyclic)",
                    match_tolerance=CYCLIC_MATCH_TOLERANCE,
                )
            )
        else:
            patches.append(patch)
    notes = dict(getattr(mesh, "notes", None) or {})
    notes["cyclic_caps"] = {
        "inlet": inlet,
        "outlet": outlet,
        "rotation": int(CAP_ROTATION),
        "translation": [float(v) for v in translation],
    }
    paired = replace(
        mesh,
        faces=type(mesh.faces)(offsets, rolled),
        patches=tuple(patches),
        notes=notes,
    )
    partner = base_in + (len_in - j_out) % len_in
    points = np.asarray(mesh.points, dtype=float)
    outlet_labels = rolled[pos_out]
    inlet_labels = values[partner]
    residual = float(
        np.abs(points[outlet_labels] - translation - points[inlet_labels]).max()
    )
    point_pairs = np.unique(np.column_stack([outlet_labels, inlet_labels]), axis=0)
    sources = np.unique(point_pairs[:, 0])
    targets = np.unique(point_pairs[:, 1])
    one_to_one = bool(
        len(sources) == len(point_pairs) == len(targets)
        and (not np.intersect1d(sources, targets).size)
    )
    return {
        "mesh": paired,
        "rotation": int(CAP_ROTATION),
        "face_pairs": np.column_stack([first.faces, second.faces]).astype(np.int64),
        "point_pairs": point_pairs.astype(np.int64),
        "translation": translation,
        "max_vertex_rule_error": residual,
        "rule_satisfied": bool(residual <= float(tol)),
        "n_faces": n_faces,
        "tol": float(tol),
        "point_map_one_to_one": one_to_one,
    }
