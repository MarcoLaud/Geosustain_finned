"""Transport dictionaries and finite-amplitude initial velocity disturbances."""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np

from geosustain_finned import foamio

CORE_ROLLS_RADIUS = 0.475

CORE_ROLLS_C = 0.2774677834042039

CORE_ROLLS_AXIAL_WAVES = 10

CORE_ROLLS_WEIGHT = 0.25

ELLIPSE_ROLLS_CLEARANCE = 0.025

ELLIPSE_ROLLS_AXIAL_WAVES = 10

ELLIPSE_ROLLS_WEIGHT = 0.25


def _fo_block(name: str, body: list[str]) -> str:
    inner = "\n".join((f"        {line}" for line in body))
    return f"    {name}\n    {{\n{inner}\n    }}"


FO_READ_SCALARS = "readScalars"

FO_WRITE_SCALARS = "writeScalars"


def function_objects(
    resolved: Mapping[str, Any],
    sinks: list[float],
    *,
    steady: bool = False,
    restart_time: float | None = None,
) -> str:
    """The ``functions`` block of ``controlDict``: transport the scalars before computing their bulk temperatures and wall gradients."""
    reynolds = float(resolved["flow"]["Re"])
    prandtl = [float(value) for value in resolved["flow"]["Pr"]]
    scalars = " ".join((foamio.scalar_field_name(pr) for pr in prandtl))
    written = (
        scalars
        if steady
        else " ".join(
            (
                f"{foamio.scalar_field_name(pr)} {foamio.scalar_field_name(pr)}_0"
                for pr in prandtl
            )
        )
    )
    every_step = [
        'libs            ("libfieldFunctionObjects.so");',
        "executeControl  timeStep;",
        "writeControl    timeStep;",
        "writeInterval   1;",
        "log             false;",
        "writeFields     false;",
    ]
    derived = [
        'libs            ("libfieldFunctionObjects.so");',
        "executeControl  timeStep;",
        "writeControl    none;",
        "log             false;",
    ]
    blocks: list[str] = [
        _fo_block(
            FO_READ_SCALARS,
            [
                "type            readFields;",
                'libs            ("libfieldFunctionObjects.so");',
                f"fields          ({scalars});",
                "readOnStart     true;",
                "executeControl  timeStep;",
                "writeControl    none;",
                "log             false;",
            ],
        )
    ]
    for pr, sink in zip(prandtl, sinks, strict=True):
        field = foamio.scalar_field_name(pr)
        blocks.append(
            foamio.render_template(
                "scalarTransport",
                {
                    "name": f"transport_{field}",
                    "field": field,
                    "diffusivity": foamio.foam_float(1.0 / (reynolds * pr)),
                    "sink": foamio.foam_float(sink),
                },
            ).rstrip("\n")
        )
    blocks.append(
        _fo_block(
            FO_WRITE_SCALARS,
            [
                "type            writeObjects;",
                'libs            ("libutilityFunctionObjects.so");',
                f"objects         ({written});",
                "writeOption     anyWrite;",
                "executeControl  timeStep;",
                "writeControl    writeTime;",
                "log             false;",
            ],
        )
    )
    blocks.append(
        _fo_block(
            "velocityComponents",
            ["type            components;", "field           U;", *derived],
        )
    )
    blocks.append(
        _fo_block(
            "velocityMagSqr",
            ["type            magSqr;", "field           U;", *derived],
        )
    )
    averaged = ["U", *(foamio.scalar_field_name(pr) for pr in prandtl)]
    average_fields = "\n".join(
        (
            f"            {name} {{ mean on; prime2Mean on; base time; }}"
            for name in averaged
        )
    )
    if not steady:
        reset = (
            []
            if restart_time is None
            else [f"restartTime     {foamio.foam_float(restart_time)};"]
        )
        blocks.append(
            _fo_block(
                "fieldAverage",
                [
                    "type            fieldAverage;",
                    'libs            ("libfieldFunctionObjects.so");',
                    "executeControl  timeStep;",
                    "writeControl    writeTime;",
                    "restartOnRestart false;",
                    "restartOnOutput false;",
                    "periodicRestart false;",
                    *reset,
                    "log             false;",
                    "fields",
                    "(",
                    *average_fields.split("\n"),
                    ");",
                ],
            )
        )
    blocks.append(
        _fo_block(
            foamio.FO_BULK_VELOCITY,
            [
                "type            volFieldValue;",
                "regionType      all;",
                "operation       volAverage;",
                "fields          (U);",
                *every_step,
            ],
        )
    )
    for pr in prandtl:
        field = foamio.scalar_field_name(pr)
        blocks.append(
            _fo_block(
                f"gradient_{field}",
                ["type            grad;", f"field           {field};", *derived],
            )
        )
        blocks.append(
            _fo_block(
                foamio.fo_name_bulk_temperature(pr),
                [
                    "type            volFieldValue;",
                    "regionType      all;",
                    "operation       weightedVolAverage;",
                    "weightField     Ux;",
                    f"fields          ({field});",
                    *every_step,
                ],
            )
        )
        blocks.append(
            _fo_block(
                foamio.fo_name_wall_heat(pr),
                [
                    "type            surfaceFieldValue;",
                    "regionType      patch;",
                    "name            wall;",
                    "operation       areaNormalIntegrate;",
                    f"fields          (grad({field}));",
                    "surfaceFormat   none;",
                    *every_step,
                ],
            )
        )
    blocks.append(
        _fo_block(
            foamio.FO_WALL_FORCES,
            [
                "type            forces;",
                'libs            ("libforces.so");',
                "patches         (wall);",
                "p               p;",
                "U               U;",
                "rho             rhoInf;",
                "rhoInf          1;",
                "pRef            0;",
                "CofR            (0 0 0);",
                "executeControl  timeStep;",
                "writeControl    timeStep;",
                "writeInterval   1;",
                "log             false;",
            ],
        )
    )
    if not steady:
        blocks.append(
            _fo_block(
                foamio.FO_FLUCTUATION,
                [
                    "type            volFieldValue;",
                    "regionType      all;",
                    "operation       volAverage;",
                    "fields          (UPrime2Mean);",
                    *every_step,
                ],
            )
        )
    blocks.append(
        _fo_block(
            foamio.FO_KINETIC_ENERGY,
            [
                "type            volFieldValue;",
                "regionType      all;",
                "operation       volIntegrate;",
                "fields          (magSqr(U));",
                *every_step,
            ],
        )
    )
    return "\n\n".join(blocks)


def core_rolls_disturbance(points: np.ndarray, *, length: float) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    x, y, z = (pts[:, 0], pts[:, 1], pts[:, 2])
    big_y, big_z = (y / CORE_ROLLS_RADIUS, z / CORE_ROLLS_RADIUS)
    g = np.maximum(1.0 - big_y * big_y - big_z * big_z, 0.0)
    g2 = g * g
    g3 = g2 * g
    wave = CORE_ROLLS_WEIGHT * np.sin(
        2.0 * math.pi * CORE_ROLLS_AXIAL_WAVES * x / float(length)
    )
    core = big_y + 2.0 * big_y * big_z * wave
    out = np.zeros_like(pts)
    out[:, 1] = (
        CORE_ROLLS_C * (-6.0 * big_z * g2 * core + g3 * (2.0 * big_y * wave)) + 0.0
    )
    out[:, 2] = (
        CORE_ROLLS_C * (6.0 * big_y * g2 * core - g3 * (1.0 + 2.0 * big_z * wave)) + 0.0
    )
    return out


def ellipse_rolls_constants() -> dict[str, float]:
    with localcontext() as context:
        context.prec = 50
        z = (Decimal(43).sqrt() - 6) / 7
        c = (
            Decimal("0.2")
            * Decimal(2).sqrt()
            / (Decimal("0.5") * (1 - z * z) ** 3 * (1 + z / 2))
        )
        return {"z_star": float(z), "C": float(c)}


def ellipse_rolls_support(a: float, b: float) -> tuple[float, float, float]:
    """``(kappa, A, B)`` of the inner ellipse. ``kappa = 1 - 0.025/b`` (binary64), ``A = kappa a``,
    ``B = kappa b``.  The homothetic inner ellipse's support function is ``kappa`` times the
    outer one's, so their support planes are at least ``(1 - kappa) b = 0.025`` apart in every
    normal direction (0.010 beyond the analytic fin height 0.015)."""
    kappa = 1.0 - ELLIPSE_ROLLS_CLEARANCE / float(b)
    return (kappa, kappa * float(a), kappa * float(b))


def ellipse_core_rolls_disturbance(
    points: np.ndarray, *, a: float, b: float, length: float, c: float
) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    _, big_a, big_b = ellipse_rolls_support(a, b)
    big_y, big_z = (pts[:, 1] / big_a, pts[:, 2] / big_b)
    g = np.maximum(1.0 - big_y * big_y - big_z * big_z, 0.0)
    g2 = g * g
    g3 = g2 * g
    wave = ELLIPSE_ROLLS_WEIGHT * np.sin(
        2.0 * math.pi * ELLIPSE_ROLLS_AXIAL_WAVES * pts[:, 0] / float(length)
    )
    core = big_y + 2.0 * big_y * big_z * wave
    out = np.zeros_like(pts)
    out[:, 1] = c * (-6.0 * big_z * g2 * core + 2.0 * big_y * wave * g3) + 0.0
    out[:, 2] = (
        -c
        * (big_b / big_a)
        * (-6.0 * big_y * g2 * core + (1.0 + 2.0 * big_z * wave) * g3)
        + 0.0
    )
    return out


STEADY_SCALAR_CONVECTION = "Gauss deferredCorrection linear"


def _scalar_div_schemes(prandtl: list[float], scheme: str = "Gauss linear") -> str:
    return "\n".join(
        (f"    div(phi,{foamio.scalar_field_name(pr)}) {scheme};" for pr in prandtl)
    )


def _write_steady_system(
    system: Path, resolved: Mapping[str, Any], sinks: list[float]
) -> None:
    """``controlDict``, ``fvSchemes`` and ``fvSolution`` of the steady path from
    ``templates/*.steady``.  ``endTime`` and the one write are
    ``run.steady.max_iterations`` (``deltaT 1``: labels are iterations).  Each scalar solves
    with PBiCGStab to ``1e-10`` absolute / ``0.1`` relative per iteration, with ``maxIter 200``
    as a computational ceiling, and has no relaxation factor.  Its convection term is
    :data:`STEADY_SCALAR_CONVECTION` (deferred correction to ``Gauss linear``)."""
    prandtl = [float(value) for value in resolved["flow"]["Pr"]]
    iterations = int(resolved["run"]["steady"]["max_iterations"])
    (system / "controlDict").write_text(
        foamio.render_template(
            "controlDict.steady",
            {
                "end_time": iterations,
                "write_interval": iterations,
                "functions": function_objects(resolved, sinks, steady=True),
            },
        ),
        encoding="utf-8",
    )
    (system / "fvSchemes").write_text(
        foamio.render_template(
            "fvSchemes.steady",
            {
                "scalar_div_schemes": _scalar_div_schemes(
                    prandtl, STEADY_SCALAR_CONVECTION
                )
            },
        ),
        encoding="utf-8",
    )
    solver_entries = [
        f"\n    {foamio.scalar_field_name(pr)}\n    {{\n        solver          PBiCGStab;\n        preconditioner  DILU;\n        tolerance       1e-10;\n        relTol          0.1;\n        maxIter         200;\n    }}\n"
        for pr in prandtl
    ]
    (system / "fvSolution").write_text(
        foamio.render_template(
            "fvSolution.steady",
            {
                "scalar_solvers": "".join(solver_entries),
                "n_non_orthogonal_correctors": 1,
            },
        ),
        encoding="utf-8",
    )


def write_fields(
    case_dir: Path,
    resolved: Mapping[str, Any],
    velocity: np.ndarray | None,
    temperatures: list[np.ndarray] | None = None,
) -> None:
    """``0/U``, ``0/p`` and one ``0/T_<Pr>`` per scalar."""
    zero = case_dir / "0"
    zero.mkdir(parents=True, exist_ok=True)
    cyclic = {"type": "cyclic"}
    if velocity is not None:
        foamio.write_field(
            zero / "U",
            "U",
            dimensions="[0 1 -1 0 0 0 0]",
            internal=velocity,
            boundary={"wall": {"type": "noSlip"}, "inlet": cyclic, "outlet": cyclic},
        )
    foamio.write_field(
        zero / "p",
        "p",
        dimensions="[0 2 -2 0 0 0 0]",
        internal=0.0,
        boundary={"wall": {"type": "zeroGradient"}, "inlet": cyclic, "outlet": cyclic},
    )
    for index, pr in enumerate(resolved["flow"]["Pr"]):
        name = foamio.scalar_field_name(float(pr))
        foamio.write_field(
            zero / name,
            name,
            dimensions="[0 0 0 1 0 0 0]",
            internal=1.0 if temperatures is None else temperatures[index],
            boundary={
                "wall": {"type": "fixedValue", "value": "uniform 1"},
                "inlet": cyclic,
                "outlet": cyclic,
            },
        )
