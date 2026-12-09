"""Finite-volume connectivity, initial conditions, transport and case generation."""

from dataclasses import replace

import numpy as np
import pytest

from geosustain_finned import (
    cases,
    collar,
    layers,
    periodic,
    polymesh,
)
from geosustain_finned.run import check_quality


def settings(preset):
    return cases.Settings(preset, 3300, (20, 40, 75), 12, 0.0004, 12, 1)


@pytest.fixture(scope="module")
def reversal():
    config = settings("finned-ellipse")
    section = cases.geometry(config)
    layout, wall, core = cases.fitted_sections()
    mid = layout.M
    built = collar.assemble(layout, wall, core, section, [mid - 1, mid, mid + 1])
    shift = [built.x[-1] - built.x[0], 0.0, 0.0]
    return config, section, periodic.cyclic_cap_pairing(built.mesh, shift)


def test_periodic_fitted_reversal(reversal):
    _, _, paired = reversal
    assert paired["point_map_one_to_one"] and paired["rule_satisfied"]
    assert paired["max_vertex_rule_error"] == 0.0
    mesh = paired["mesh"]
    assert (mesh.n_cells, mesh.n_faces) == (31744, 113912)
    assert mesh.patch("inlet").type == "cyclic"
    assert mesh.patch("inlet").separation == tuple(
        -np.asarray(mesh.patch("outlet").separation)
    )
    _, volumes = layers.cell_centres_and_volumes(mesh)
    assert min(volumes) > 0


def test_fitted_mesh_roundtrip(reversal, tmp_path):
    _, _, paired = reversal
    mesh = paired["mesh"]
    polymesh.write_polymesh(mesh, tmp_path)
    reread = polymesh.read_polymesh(tmp_path)
    for k in ("points", "owner", "neighbour"):
        np.testing.assert_array_equal(getattr(reread, k), getattr(mesh, k))
    np.testing.assert_array_equal(reread.faces.values, mesh.faces.values)
    np.testing.assert_array_equal(reread.faces.offsets, mesh.faces.offsets)


@pytest.mark.parametrize("preset", ["finned-circle", "finned-ellipse"])
def test_core_rolls_are_confined_and_bulk_normalised(preset):
    cfg = settings(preset)
    section = cases.geometry(cfg)
    a, b = section.curve.a, section.curve.b
    p = np.array(
        [[0, 0, 0], [0.5, 0.1 * a, 0.15 * b], [0.5, a * 0.998, 0], [0.5, 0, 0.998 * b]]
    )
    vol = np.array([0.1, 0.2, 0.3, 0.4])
    v = cases.initial_velocity(cfg, section, p, vol)
    assert np.average(v[:, 0], weights=vol) == pytest.approx(1)
    assert np.linalg.norm(v[:2, 1:]) > 0
    np.testing.assert_array_equal(v[2:, 1:], 0)


@pytest.mark.parametrize(
    "preset,count", [("smooth-circle", 14172), ("smooth-ellipse", 20008)]
)
def test_standalone_steady_case(preset, count, tmp_path):
    path = tmp_path / "pipe"
    cfg = replace(settings(preset), end=10, reynolds=500, prandtl=(7.0, 20.0))
    config = cases.prepare(path, cfg)
    assert config["cells"] == count
    assert (path / "0/T_7").is_file() and (path / "0/T_20").is_file()
    assert "simpleFoam;" in (path / "system/controlDict").read_text()
    assert all(v < 0 for v in config["temperature_sinks"])
    with pytest.raises(FileExistsError):
        cases.prepare(path, cfg)


@pytest.mark.parametrize(
    "kwargs",
    [{"dt": 0}, {"reynolds": float("inf")}, {"prandtl": (20, 20)}, {"ranks": 0}],
)
def test_bad_configuration_does_not_create_output(kwargs, tmp_path):
    with pytest.raises(ValueError):
        cases.prepare(tmp_path / "pipe", replace(settings("finned-circle"), **kwargs))
    assert not (tmp_path / "pipe").exists()


def test_quality_limits_use_native_statistics():
    log = "Mesh OK.\nMesh non-orthogonality Max: 40.1 average: 8\nMax skewness = 1.5 OK.\nMinimum face area = 1e-07.\nMin volume = 1e-09."
    check_quality(log)
    for a, b in [
        ("40.1", "65"),
        ("average: 8", "average: 15"),
        ("1.5", "4"),
        ("1e-09", "0"),
        ("Mesh OK.", "Failed 1 mesh checks."),
    ]:
        with pytest.raises(ValueError):
            check_quality(log.replace(a, b))
