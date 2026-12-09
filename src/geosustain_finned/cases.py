"""Prepare the four pipe cases, including all initial and boundary conditions."""

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import (
    collar,
    correlations,
    foamio,
    layers,
    numerics,
    periodic,
    polymesh,
    section_mesh,
)
from .geometry import make_base_curve, make_section

DATA = Path(__file__).with_name("data")
PRESETS = ("smooth-circle", "smooth-ellipse", "finned-circle", "finned-ellipse")


@dataclass(frozen=True)
class Settings:
    preset: str
    reynolds: float
    prandtl: tuple[float, ...]
    end: float
    dt: float
    write_interval: float
    ranks: int

    @property
    def steady(self):
        return self.preset.startswith("smooth-")

    @property
    def ellipse(self):
        return self.preset.endswith("-ellipse")

    def validate(self):
        if self.preset not in PRESETS:
            raise ValueError(f"Unknown case {self.preset!r}.")
        if not self.prandtl or any(
            not math.isfinite(v) or v <= 0
            for v in (
                self.reynolds,
                self.end,
                self.dt,
                self.write_interval,
                *self.prandtl,
            )
        ):
            raise ValueError(
                "Re, Pr, time step, end time and write interval must be finite and positive."
            )
        names = [foamio.scalar_field_name(x) for x in self.prandtl]
        if len(set(names)) != len(names):
            raise ValueError("Each Pr must generate a distinct temperature field name.")
        if self.ranks < 1:
            raise ValueError("The number of MPI ranks must be positive.")
        if self.steady and not float(self.end).is_integer():
            raise ValueError("The steady solver uses an integer iteration count.")
        if not self.steady:
            for n in (self.end / self.dt, self.write_interval / self.dt):
                if not math.isclose(n, round(n), rel_tol=0, abs_tol=1e-7) or n < 1:
                    raise ValueError(
                        "End time and write interval must be positive multiples of the fixed time step."
                    )
            if self.write_interval > self.end:
                raise ValueError("The write interval must not exceed the end time.")


def geometry(settings):
    curve = make_base_curve(
        "ellipse" if settings.ellipse else "circle", 2 if settings.ellipse else 1
    )
    if settings.steady:
        return make_section(curve, length=2.0)
    return make_section(
        curve,
        n_fin=16,
        height=0.015,
        twist="alternating",
        twist_angle=2 * math.pi,
        length=35.0,
    )


def fitted_sections():
    """Load the cross-sectional topology and station spacing of the fixed 2:1 ellipse."""
    layout = collar.Layout(**json.loads((DATA / "layout.json").read_text()))
    sections = []
    for name in ("collar", "core"):
        with np.load(DATA / (name + ".npz"), allow_pickle=False) as arrays:
            groups = sorted(
                int(k.split("_")[1]) for k in arrays if k.startswith("cells_")
            )
            cells = tuple(arrays[f"cells_{i}"] for i in groups)
            ids = tuple(arrays[f"ids_{i}"] for i in groups)
            info = {k[5:]: arrays[k] for k in arrays if k.startswith("info_")}
            sections.append(
                collar.Section2D(
                    arrays["coords"], cells, ids, sum(map(len, cells)), info
                )
            )
    return layout, *sections


def fitted_mesh(section):
    layout, wall, core = fitted_sections()
    stations = periodic.full_period_stations(layout)
    mesh = collar.assemble(layout, wall, core, section, stations).mesh
    paired = periodic.cyclic_cap_pairing(mesh, [section.L, 0, 0], tol=0.0)
    if not paired["rule_satisfied"] or not paired["point_map_one_to_one"]:
        raise ValueError("The periodic caps do not match under the axial translation.")
    mesh = paired["mesh"]
    if (mesh.n_cells, mesh.n_faces) != (13713408, 42182960):
        raise ValueError("Unexpected cell or face count in the fitted mesh.")
    return mesh


def initial_velocity(settings, section, centres, volumes):
    """Normalize the axial profile using the actual finite-volume cell volumes."""
    a, b = section.curve.a, section.curve.b
    axial = 2 * np.maximum(
        0.0, 1.0 - (centres[:, 1] / a) ** 2 - (centres[:, 2] / b) ** 2
    )
    if settings.steady:
        u = np.random.default_rng(1).uniform(-0.2, 0.2, size=centres.shape)
        u[:, 0] += axial
    else:
        if settings.ellipse:
            u = numerics.ellipse_core_rolls_disturbance(
                centres,
                a=a,
                b=b,
                length=section.L,
                c=numerics.ellipse_rolls_constants()["C"],
            )
        else:
            u = numerics.core_rolls_disturbance(centres, length=section.L)
        u[:, 0] = axial
    u[:, 0] *= volumes.sum() / np.dot(u[:, 0], volumes)
    return u


def write_case(path, settings):
    section = geometry(settings)
    if settings.preset == "finned-ellipse":
        mesh = fitted_mesh(section)
        polymesh.write_polymesh(mesh, path)
    else:
        level = "coarse" if settings.steady else "base"
        mesh = layers.extrude(
            section_mesh.make_section_mesh(section, level),
            section,
            4 if settings.steady else 1120,
        )
        foamio.write_polymesh(mesh, path)
    centres, volumes = layers.cell_centres_and_volumes(mesh)
    if not np.all(np.isfinite(volumes)) or np.min(volumes) <= 0:
        raise ValueError("The mesh contains a non-positive or non-finite cell volume.")
    area = (
        volumes.sum() / section.L
        if settings.preset == "finned-ellipse"
        else section.fluid_area(0.0)
    )
    perimeter = section.curve.perimeter
    sinks = [
        -correlations.nu_reg_hidman(settings.reynolds, pr)
        * perimeter
        / (area * settings.reynolds * pr)
        for pr in settings.prandtl
    ]
    config = {"flow": {"Re": settings.reynolds, "Pr": settings.prandtl}}
    velocity = initial_velocity(settings, section, centres, volumes)
    numerics.write_fields(path, config, velocity)
    system = path / "system"
    system.mkdir()

    def render(folder, name, values, template=None):
        (folder / name).write_text(foamio.render_template(template or name, values))

    if settings.steady:
        config["run"] = {"steady": {"max_iterations": int(settings.end)}}
        numerics._write_steady_system(system, config, sinks)
    else:
        functions = numerics.function_objects(config, sinks)
        if settings.ellipse:
            fields = " ".join(foamio.scalar_field_name(x) for x in settings.prandtl)
            functions += "\n" + numerics._fo_block(
                "temperatureExtrema",
                [
                    "type fieldMinMax;",
                    'libs ("libfieldFunctionObjects.so");',
                    "mode component;",
                    f"fields ({fields});",
                    "location true;",
                    "executeControl timeStep;",
                    "executeInterval 100;",
                    "writeControl timeStep;",
                    "writeInterval 100;",
                    "log false;",
                ],
            )
        render(
            system,
            "controlDict",
            dict(
                application="pimpleFoam",
                start_from="startTime",
                start_time=0,
                end_time=settings.end,
                delta_t=settings.dt,
                write_interval=settings.write_interval,
                adjust_time_step="no",
                max_co=0.4,
                max_dt=0.01,
                functions=functions,
            ),
        )
        scheme = "Gauss upwind" if settings.ellipse else "Gauss linear"
        render(
            system,
            "fvSchemes",
            {
                "scalar_div_schemes": numerics._scalar_div_schemes(
                    settings.prandtl, scheme
                )
            },
        )
        names = [
            foamio.scalar_field_name(pr) + suffix
            for pr in settings.prandtl
            for suffix in ("", "Final")
        ]
        solvers = "\n".join(
            f"{name} {{ solver PBiCGStab; preconditioner DILU; tolerance 1e-08; relTol 0; }}"
            for name in names
        )
        render(
            system,
            "fvSolution",
            dict(scalar_solvers=solvers, n_correctors=2, n_non_orthogonal_correctors=1),
        )
    render(system, "decomposeParDict", {"n_subdomains": settings.ranks})
    render(
        path / "constant", "transportProperties", {"nu": repr(1.0 / settings.reynolds)}
    )
    render(path / "constant", "fvOptions", {"ubar": "1.0"})
    render(path / "constant", "turbulenceProperties", {})
    metadata = {
        "preset": settings.preset,
        "solver": "simpleFoam" if settings.steady else "pimpleFoam",
        "Re": settings.reynolds,
        "Pr": settings.prandtl,
        "Ub": 1.0,
        "Dh": 1.0,
        "length": section.L,
        "nominal_area": perimeter * section.L,
        "ranks": settings.ranks,
        "cells": mesh.n_cells,
        "temperature_sinks": sinks,
        "time_step": 1.0 if settings.steady else settings.dt,
        "end": settings.end,
    }
    (path / "pipe.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def prepare(path, settings):
    """Publish a complete new case only after mesh and field construction succeeds."""
    settings.validate()
    path = Path(path).absolute()
    if os.path.lexists(path):
        raise FileExistsError(f"Choose a new output directory: {path} already exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pipe-", dir=path.parent) as tmp:
        case = Path(tmp) / "case"
        case.mkdir()
        result = write_case(case, settings)
        if os.path.lexists(path):
            raise FileExistsError(path)
        case.rename(path)
    return result
