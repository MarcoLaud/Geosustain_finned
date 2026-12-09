"""Darcy friction and nominal-area Nusselt numbers from measured wall heat flux."""

import json
import math
from pathlib import Path

import numpy as np

from . import foamio


def summarize(case, start=None, end=None):
    """Report the last steady iterate or an explicitly selected fixed-step time interval (start, end]."""
    case = Path(case)
    meta = json.loads((case / "pipe.json").read_text())
    steady = meta["solver"] == "simpleFoam"
    if (steady and (start is not None or end is not None)) or (
        not steady and (start is None or end is None)
    ):
        raise ValueError(
            "Use the last iterate for steady cases and supply both --start and --end for transient runs."
        )
    if not steady and (
        not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start
    ):
        raise ValueError(
            "The averaging interval must have finite bounds with 0 <= start < end."
        )
    log = case / ("log." + meta["solver"])
    with log.open(errors="replace") as lines:
        frame = foamio.parse_solver_log(lines).set_index("t")
    if (
        frame.empty
        or not frame.index.is_unique
        or not frame.index.is_monotonic_increasing
    ):
        raise ValueError("A single, ordered solver history is required.")

    def read(name):
        out = foamio.read_function_object(case, name).set_index("t")
        return out.iloc[:, 0].reindex(frame.index)

    frame["ub"] = read(foamio.FO_BULK_VELOCITY)
    frame["f"] = 2 * frame.a_x * meta["Dh"] / frame.ub**2
    for pr in meta["Pr"]:
        tb = read(foamio.fo_name_bulk_temperature(pr))
        gradient = read(foamio.fo_name_wall_heat(pr))
        # OpenFOAM writes the integrated inward heat input divided by diffusivity.
        frame[f"Nu_{pr:g}"] = gradient * meta["Dh"] / (meta["nominal_area"] * (1 - tb))
    step = meta["time_step"]
    eps = step * 1.0e-5
    if steady:
        if abs(frame.index[-1] - meta["end"]) > eps:
            raise ValueError("The final steady iteration is missing.")
        window = frame.tail(1)
    else:
        window = frame[(frame.index > start + eps) & (frame.index <= end + eps)]
        if (
            start < frame.index[0] - step - eps
            or end > frame.index[-1] + eps
            or window.empty
            or not np.allclose(np.diff(window.index), step, atol=eps, rtol=0)
            or window.index[0] > start + step + eps
            or window.index[-1] < end - step + eps
        ):
            raise ValueError(
                "The fixed-step history does not cover the requested interval."
            )
    columns = ["f", *[f"Nu_{pr:g}" for pr in meta["Pr"]]]
    if not np.isfinite(window[columns].to_numpy()).all():
        raise ValueError("Incomplete or non-finite friction/thermal measurements.")
    return {
        "samples": len(window),
        "first": float(window.index[0]),
        "last": float(window.index[-1]),
        "Darcy_f": float(window.f.mean()),
        "Nu": {f"{pr:g}": float(window[f"Nu_{pr:g}"].mean()) for pr in meta["Pr"]},
    }
