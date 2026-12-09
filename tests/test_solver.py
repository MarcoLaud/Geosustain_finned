"""Run small real OpenFOAM cases when its binaries are on PATH."""

import shutil

import numpy as np
import pytest

from geosustain_finned import cases, collar, geometry, layers, periodic
from geosustain_finned.results import summarize
from geosustain_finned.run import run


@pytest.mark.native
@pytest.mark.parametrize(
    "preset,exact_f_re,exact_nu",
    [("smooth-circle", 64.0, 6.0), ("smooth-ellipse", 67.29321448, 6.30873886)],
)
def test_steady_reference(tmp_path, preset, exact_f_re, exact_nu):
    if not shutil.which("simpleFoam"):
        pytest.skip("Activate OpenFOAM.com v2506 to run the solver.")
    cfg = cases.Settings(preset, 500, (20, 40, 75), 3000, 1, 3000, 1)
    case = tmp_path / "pipe"
    cases.prepare(case, cfg)
    run(case)
    s = summarize(case)
    assert s["samples"] == 1
    assert s["Darcy_f"] * 500 == pytest.approx(exact_f_re, rel=0.002)
    assert all(v == pytest.approx(exact_nu, rel=0.0015) for v in s["Nu"].values())


@pytest.mark.native
@pytest.mark.parametrize("preset", ["finned-circle", "finned-ellipse"])
def test_transient_transport_on_short_mesh(preset, tmp_path, monkeypatch):
    """Test both transient solver dictionaries with finite-volume fields on a short pipe."""
    if not shutil.which("pimpleFoam"):
        pytest.skip("Activate OpenFOAM.com v2506 to run the solver.")
    cfg = cases.Settings(preset, 3300, (20, 40, 75), 0.002, 0.0004, 0.002, 1)
    if cfg.ellipse:
        layout, wall, core = cases.fitted_sections()
        section = cases.geometry(cfg)
        mid = layout.M
        b = collar.assemble(layout, wall, core, section, [mid - 1, mid, mid + 1])
        length = float(b.x[-1] - b.x[0])
        m = periodic.cyclic_cap_pairing(b.mesh, [length, 0, 0])["mesh"]
        m.points[:, 0] -= b.x[0]
        monkeypatch.setattr(cases, "fitted_mesh", lambda section: m)
        monkeypatch.setattr(
            cases,
            "geometry",
            lambda settings: geometry.make_section(
                section.curve, n_fin=16, length=length
            ),
        )
    else:
        section = geometry.make_section(
            geometry.make_base_curve("circle"), n_fin=16, length=0.1
        )
        extrude = layers.extrude
        monkeypatch.setattr(cases, "geometry", lambda settings: section)
        monkeypatch.setattr(
            layers, "extrude", lambda plane, section, n: extrude(plane, section, 4)
        )
    case = tmp_path / "pipe"
    cases.prepare(case, cfg)
    schemes = (case / "system/fvSchemes").read_text()
    expected = "upwind" if cfg.ellipse else "linear"
    assert all(f"div(phi,T_{pr}) Gauss {expected};" in schemes for pr in (20, 40, 75))
    run(case)
    s = summarize(case, 0, 0.002)
    assert s["samples"] == 5 and np.isfinite(s["Darcy_f"])
    assert all(np.isfinite(v) for v in s["Nu"].values())
    with pytest.raises(ValueError):
        summarize(case, 0, 0.01)
