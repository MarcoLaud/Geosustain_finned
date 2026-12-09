from __future__ import annotations

import geometry_reference as refgeom
import numpy as np
import pytest
from geometry_reference import (
    CURVE_CASES,
    FIN_BASE_WIDTH,
    FIN_HEIGHT,
    FIN_TOP_WIDTH,
    L_ALT16,
    L_SMOOTH,
    N_FIN,
    TWIST_ANGLE,
    TWIST_LAWS,
    CurveCase,
)

from geosustain_finned import geometry

RTOL_CURVE_QUADRATURE = 1e-09
RTOL_DH_DEFINITION = 1e-12
ATOL_DH_IS_ONE = 1e-08
RTOL_SMOOTH_SECTION = 1e-05
ATOL_ON_CURVE = 1e-09
RTOL_ARC_LENGTH = 1e-06
ATOL_UNIT_VECTOR = 1e-09
ATOL_NORMAL_DIRECTION = 1e-06
ATOL_THETA = 1e-12
RTOL_FLUID_AREA = 0.001
RTOL_WETTED_PERIMETER = 0.01
RTOL_FIN_SIZE = 0.01
ATOL_FIN_POSITION = 1e-06
ATOL_ROTATED_POLYGON = 1e-05
DS_POLYGON = 0.002
TWIST_STATIONS = (
    0.0,
    L_ALT16 / 10.0,
    L_ALT16 / 4.0,
    L_ALT16 / 3.0,
    L_ALT16 / 2.0,
    L_ALT16,
)
CURVE_IDS = [case.name for case in CURVE_CASES]


def make_curve(case: CurveCase):
    module = geometry
    factory = module.make_base_curve
    return factory(case.base, aspect_ratio=case.aspect_ratio, asymmetry=case.asymmetry)


def make_fin_profile(*, corner_radius: float = 0.0):
    module = geometry
    fin_profile = module.FinProfile
    return fin_profile(
        height=FIN_HEIGHT,
        base_width=FIN_BASE_WIDTH,
        top_width=FIN_TOP_WIDTH,
        corner_radius=corner_radius,
    )


def make_section(
    case: CurveCase,
    *,
    n_fin: int = N_FIN,
    twist: str = "alternating",
    twist_angle: float = TWIST_ANGLE,
    length: float = L_ALT16,
    phase: float = 0.0,
    corner_radius: float = 0.0,
):
    module = geometry
    finned_section = module.FinnedSection
    return finned_section(
        curve=make_curve(case),
        fins=make_fin_profile(corner_radius=corner_radius),
        n_fin=n_fin,
        twist=twist,
        twist_angle=twist_angle,
        L=length,
        phase=phase,
    )


def smooth_section(case: CurveCase):
    return make_section(
        case, n_fin=0, twist="straight", twist_angle=0.0, length=L_SMOOTH
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_base_curve_factory_returns_a_base_curve(case: CurveCase) -> None:
    module = geometry
    base_curve_class = module.BaseCurve
    curve = make_curve(case)
    assert isinstance(curve, base_curve_class), (
        f"make_base_curve({case.base!r}) returned {type(curve).__name__}, which is not a geometry.BaseCurve."
    )
    for name in ("point", "normal", "area", "perimeter", "hydraulic_diameter"):
        assert hasattr(curve, name), f"BaseCurve has no `{name}`."


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_base_curve_area_matches_quadrature(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    assert make_curve(case).area == pytest.approx(
        reference.area, rel=RTOL_CURVE_QUADRATURE
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_base_curve_perimeter_matches_quadrature(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    assert make_curve(case).perimeter == pytest.approx(
        reference.perimeter, rel=RTOL_CURVE_QUADRATURE
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_hydraulic_diameter_is_four_area_over_perimeter(case: CurveCase) -> None:
    curve = make_curve(case)
    assert curve.hydraulic_diameter == pytest.approx(
        4.0 * curve.area / curve.perimeter, rel=RTOL_DH_DEFINITION
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_hydraulic_diameter_is_one_after_scaling(case: CurveCase) -> None:
    curve = make_curve(case)
    assert curve.hydraulic_diameter == pytest.approx(1.0, abs=ATOL_DH_IS_ONE), (
        f"{case.base} with AR={case.aspect_ratio} must be scaled to D_h = 1; got {curve.hydraulic_diameter!r}."
    )


@pytest.mark.unit
def test_circle_of_unit_hydraulic_diameter_has_radius_one_half() -> None:
    curve = make_curve(CURVE_CASES[0])
    assert curve.area == pytest.approx(np.pi / 4.0, rel=RTOL_CURVE_QUADRATURE)
    assert curve.perimeter == pytest.approx(np.pi, rel=RTOL_CURVE_QUADRATURE)


@pytest.mark.unit
def test_ellipse_ar2_reproduces_the_shah_and_london_laminar_values() -> None:
    case = CURVE_CASES[1]
    curve = make_curve(case)
    a = np.sqrt(curve.area * case.aspect_ratio / np.pi)
    b = a / case.aspect_ratio
    d_h = curve.hydraulic_diameter
    f_re = 8.0 * d_h**2 * (a**2 + b**2) / (a**2 * b**2)
    nusselt = 3.0 * d_h**2 * (a**2 + b**2) / (4.0 * a**2 * b**2)
    assert f_re == pytest.approx(67.29, rel=0.001)
    assert nusselt == pytest.approx(6.31, rel=0.001)


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_point_is_parametrised_by_arc_length(case: CurveCase) -> None:
    curve = make_curve(case)
    reference = refgeom.ref_curve_for(case)
    s = np.linspace(0.0, reference.perimeter, 401, endpoint=False)
    step = 0.0001
    here = np.asarray([curve.point(value) for value in s], dtype=float).reshape(-1, 2)
    there = np.asarray([curve.point(value + step) for value in s], dtype=float).reshape(
        -1, 2
    )
    chord = np.linalg.norm(there - here, axis=1)
    assert np.abs(chord / step - 1.0).max() < RTOL_ARC_LENGTH, (
        "|point(s + ds) - point(s)| must equal ds: point() is parametrised by arc length."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_point_lies_on_the_reference_curve(case: CurveCase) -> None:
    curve = make_curve(case)
    reference = refgeom.ref_curve_for(case)
    s = np.linspace(0.0, reference.perimeter, 501, endpoint=False)
    points = np.asarray([curve.point(value) for value in s], dtype=float).reshape(-1, 2)
    _, offset = reference.project(points)
    assert np.abs(offset).max() < ATOL_ON_CURVE, (
        f"point(s) leaves the {case.base} by {np.abs(offset).max():.2e} D_h."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_point_is_periodic_in_the_perimeter(case: CurveCase) -> None:
    curve = make_curve(case)
    start = np.asarray(curve.point(0.0), dtype=float).ravel()
    wrapped = np.asarray(curve.point(curve.perimeter), dtype=float).ravel()
    assert np.linalg.norm(wrapped - start) < ATOL_ON_CURVE


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_arc_length_starts_on_the_positive_y_axis(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    start = np.asarray(make_curve(case).point(0.0), dtype=float).ravel()
    assert start[0] == pytest.approx(reference.a, rel=1e-09), (
        "s = 0 must be the point (a, 0) of the parametrisation (t = 0)."
    )
    assert start[1] == pytest.approx(0.0, abs=ATOL_ON_CURVE)


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_arc_length_runs_counter_clockwise(case: CurveCase) -> None:
    curve = make_curve(case)
    reference = refgeom.ref_curve_for(case)
    s = np.linspace(0.0, reference.perimeter, 2001, endpoint=False)
    points = np.asarray([curve.point(value) for value in s], dtype=float).reshape(-1, 2)
    assert refgeom.signed_area(points) > 0.0, (
        "point(s) traverses the base curve clockwise; parametrises it counter-clockwise."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_normal_is_the_unit_inward_normal(case: CurveCase) -> None:
    curve = make_curve(case)
    reference = refgeom.ref_curve_for(case)
    s = np.linspace(0.0, reference.perimeter, 401, endpoint=False)
    normals = np.asarray([curve.normal(value) for value in s], dtype=float).reshape(
        -1, 2
    )
    lengths = np.linalg.norm(normals, axis=1)
    assert np.abs(lengths - 1.0).max() < ATOL_UNIT_VECTOR, (
        "normal(s) is not a unit vector."
    )
    inward = reference.normal(s)
    projection = np.einsum("ij,ij->i", normals, inward)
    assert projection.min() > 0.0, (
        "normal(s) points out of the fluid; needs the inward normal."
    )
    assert np.abs(projection - 1.0).max() < ATOL_NORMAL_DIRECTION, (
        "normal(s) is not perpendicular to the wall."
    )


@pytest.mark.unit
def test_make_base_curve_rejects_an_unknown_base() -> None:
    module = geometry
    factory = module.make_base_curve
    with pytest.raises(ValueError):
        factory("triangle", aspect_ratio=1.0, asymmetry=0.0)


@pytest.mark.unit
def test_fin_profile_defaults_to_the_wall_profile_proportions() -> None:
    module = geometry
    fin_profile = module.FinProfile
    fins = fin_profile(height=FIN_HEIGHT)
    assert fins.height == pytest.approx(FIN_HEIGHT, rel=1e-12)
    assert fins.base_width == pytest.approx(2.0 * FIN_HEIGHT, rel=1e-12)
    assert fins.top_width == pytest.approx(0.7 * FIN_HEIGHT, rel=1e-12)


@pytest.mark.unit
def test_fin_profile_records_its_parameters() -> None:
    fins = make_fin_profile(corner_radius=0.001)
    assert fins.height == pytest.approx(FIN_HEIGHT, rel=1e-12)
    assert fins.base_width == pytest.approx(FIN_BASE_WIDTH, rel=1e-12)
    assert fins.top_width == pytest.approx(FIN_TOP_WIDTH, rel=1e-12)
    assert fins.corner_radius == pytest.approx(0.001, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize("twist", TWIST_LAWS)
def test_theta_follows_the_twist_law(twist: str) -> None:
    section = make_section(
        CURVE_CASES[0], twist=twist, twist_angle=TWIST_ANGLE, length=L_ALT16
    )
    for x in np.linspace(0.0, L_ALT16, 71):
        expected = refgeom.theta_reference(float(x), twist, TWIST_ANGLE, L_ALT16)
        assert section.theta(float(x)) == pytest.approx(expected, abs=ATOL_THETA), (
            f"theta({x:.4f}) of the {twist} law"
        )


@pytest.mark.unit
@pytest.mark.parametrize("twist", TWIST_LAWS)
def test_theta_vanishes_at_both_ends_of_the_period(twist: str) -> None:
    section = make_section(
        CURVE_CASES[0], twist=twist, twist_angle=TWIST_ANGLE, length=L_ALT16
    )
    assert section.theta(0.0) == pytest.approx(0.0, abs=ATOL_THETA)
    if twist != "continuous":
        assert section.theta(L_ALT16) == pytest.approx(0.0, abs=ATOL_THETA)


@pytest.mark.unit
def test_theta_alternating_peaks_at_omega_in_the_middle() -> None:
    section = make_section(CURVE_CASES[0], twist="alternating", length=L_ALT16)
    assert section.theta(L_ALT16 / 2.0) == pytest.approx(TWIST_ANGLE, abs=ATOL_THETA)
    assert section.theta(L_ALT16 / 4.0) == pytest.approx(
        TWIST_ANGLE / 2.0, abs=ATOL_THETA
    )
    assert section.theta(3.0 * L_ALT16 / 4.0) == pytest.approx(
        TWIST_ANGLE / 2.0, abs=ATOL_THETA
    )


@pytest.mark.unit
def test_theta_continuous_completes_the_twist_angle_over_the_domain() -> None:
    section = make_section(CURVE_CASES[0], twist="continuous", length=L_ALT16)
    assert section.theta(L_ALT16) == pytest.approx(TWIST_ANGLE, abs=ATOL_THETA)


@pytest.mark.unit
def test_continuous_twist_rejects_a_non_periodic_angle() -> None:
    with pytest.raises(ValueError):
        make_section(CURVE_CASES[0], twist="continuous", twist_angle=0.37, n_fin=N_FIN)


@pytest.mark.unit
def test_unknown_twist_law_is_rejected() -> None:
    with pytest.raises(ValueError):
        make_section(CURVE_CASES[0], twist="helical")


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
@pytest.mark.parametrize("finned", [False, True], ids=["smooth", "alt16"])
def test_wall_polygon_is_a_closed_counter_clockwise_polygon(
    case: CurveCase, finned: bool
) -> None:
    section = make_section(case) if finned else smooth_section(case)
    polygon = np.asarray(section.wall_polygon(0.0, DS_POLYGON), dtype=float)
    assert polygon.ndim == 2 and polygon.shape[1] == 2, (
        f"wall_polygon must return an (M, 2) array, got shape {polygon.shape}."
    )
    assert len(refgeom.open_polygon(polygon)) > 3
    assert refgeom.signed_area(polygon) > 0.0, (
        "the wall polygon runs clockwise; it must be counter-clockwise, like the base curve."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
@pytest.mark.parametrize("finned", [False, True], ids=["smooth", "alt16"])
def test_wall_polygon_honours_the_requested_spacing(
    case: CurveCase, finned: bool
) -> None:
    section = make_section(case) if finned else smooth_section(case)
    polygon = section.wall_polygon(0.0, DS_POLYGON)
    longest = refgeom.edge_lengths(polygon).max()
    assert longest <= 2.0 * DS_POLYGON, (
        f"longest polygon edge is {longest:.5f} for ds = {DS_POLYGON}; the wall (including the fin flanks and tops) must be resolved at the requested spacing."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_smooth_wall_polygon_follows_the_base_curve(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    polygon = smooth_section(case).wall_polygon(0.0, DS_POLYGON)
    _, offset = reference.project(refgeom.open_polygon(polygon))
    assert np.abs(offset).max() < ATOL_ON_CURVE
    assert refgeom.perimeter_of(polygon) == pytest.approx(
        reference.perimeter, rel=0.0001
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_smooth_section_areas_are_the_base_curve_values(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    section = smooth_section(case)
    assert section.fluid_area(0.0) == pytest.approx(
        reference.area, rel=RTOL_SMOOTH_SECTION
    )
    assert section.wetted_perimeter(0.0) == pytest.approx(
        reference.perimeter, rel=RTOL_SMOOTH_SECTION
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_fluid_area_is_the_base_area_minus_the_fin_trapezoids(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    expected = reference.area - N_FIN * refgeom.trapezoid_area(
        FIN_HEIGHT, FIN_BASE_WIDTH, FIN_TOP_WIDTH
    )
    section = make_section(case)
    for x in (0.0, L_ALT16 / 4.0, L_ALT16 / 2.0):
        assert section.fluid_area(x) == pytest.approx(expected, rel=RTOL_FLUID_AREA), (
            f"fluid_area({x}) must be A_0 - {N_FIN} x trapezoid area."
        )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_fluid_area_matches_the_wall_polygon(case: CurveCase) -> None:
    section = make_section(case)
    polygon = section.wall_polygon(0.0, DS_POLYGON)
    assert refgeom.signed_area(polygon) == pytest.approx(
        section.fluid_area(0.0), rel=0.0001
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_wetted_perimeter_counts_the_fin_faces(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    slant = refgeom.trapezoid_slant(FIN_HEIGHT, FIN_BASE_WIDTH, FIN_TOP_WIDTH)
    expected = (
        reference.perimeter
        - N_FIN * FIN_BASE_WIDTH
        + N_FIN * (2.0 * slant + FIN_TOP_WIDTH)
    )
    section = make_section(case)
    assert section.wetted_perimeter(0.0) == pytest.approx(
        expected, rel=RTOL_WETTED_PERIMETER
    )
    assert refgeom.perimeter_of(section.wall_polygon(0.0, DS_POLYGON)) == pytest.approx(
        section.wetted_perimeter(0.0), rel=0.001
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_wall_polygon_carries_exactly_n_fin_fins(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    polygon = make_section(case).wall_polygon(0.0, DS_POLYGON)
    fins = refgeom.measure_fins(polygon, reference, height=FIN_HEIGHT)
    assert len(fins) == N_FIN, (
        f"found {len(fins)} fins on the wall polygon, expected {N_FIN}."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_measured_fin_height_matches_the_profile(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    fins = refgeom.measure_fins(
        make_section(case).wall_polygon(0.0, DS_POLYGON), reference, height=FIN_HEIGHT
    )
    heights = np.array([fin.height for fin in fins])
    assert heights == pytest.approx(FIN_HEIGHT, rel=RTOL_FIN_SIZE), (
        f"measured fin heights {heights.min():.5f}..{heights.max():.5f} vs h = {FIN_HEIGHT}."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_measured_fin_base_width_matches_the_profile(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    fins = refgeom.measure_fins(
        make_section(case).wall_polygon(0.0, DS_POLYGON), reference, height=FIN_HEIGHT
    )
    widths = np.array([fin.base_width for fin in fins])
    assert widths == pytest.approx(FIN_BASE_WIDTH, rel=RTOL_FIN_SIZE), (
        f"measured base widths {widths.min():.5f}..{widths.max():.5f} vs w_b = {FIN_BASE_WIDTH}."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_fins_are_equally_spaced_in_arc_length(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    fins = refgeom.measure_fins(
        make_section(case).wall_polygon(0.0, DS_POLYGON), reference, height=FIN_HEIGHT
    )
    centres = np.array([fin.centre_s for fin in fins])
    spacing = np.diff(np.append(centres, centres[0] + reference.perimeter))
    assert spacing == pytest.approx(reference.perimeter / N_FIN, abs=ATOL_FIN_POSITION)


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_the_first_fin_sits_at_the_arc_length_origin_for_zero_phase(
    case: CurveCase,
) -> None:
    reference = refgeom.ref_curve_for(case)
    fins = refgeom.measure_fins(
        make_section(case).wall_polygon(0.0, DS_POLYGON), reference, height=FIN_HEIGHT
    )
    centres = np.array([fin.centre_s for fin in fins])
    offset = refgeom.centred_modulo(centres, reference.perimeter / N_FIN)
    assert np.abs(offset).max() < ATOL_FIN_POSITION, (
        "a fin must be centred on s = 0 when phase = 0."
    )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
@pytest.mark.parametrize("twist", TWIST_LAWS)
def test_fins_slide_along_the_wall_by_the_twist_law(
    case: CurveCase, twist: str
) -> None:
    reference = refgeom.ref_curve_for(case)
    section = make_section(case, twist=twist, twist_angle=TWIST_ANGLE, length=L_ALT16)
    pitch = reference.perimeter / N_FIN
    for x in TWIST_STATIONS:
        theta = refgeom.theta_reference(float(x), twist, TWIST_ANGLE, L_ALT16)
        expected = refgeom.fin_shift(theta, reference.perimeter)
        fins = refgeom.measure_fins(
            section.wall_polygon(float(x), DS_POLYGON), reference, height=FIN_HEIGHT
        )
        assert len(fins) == N_FIN
        centres = np.array([fin.centre_s for fin in fins])
        shift = refgeom.centred_modulo(centres - expected, pitch)
        assert np.abs(shift).max() < ATOL_FIN_POSITION, (
            f"at x = {x:.4f} the {twist} law gives theta = {theta:.6f}, so the fins must be at i P_0/n_fin + {expected:.6f} in arc length."
        )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_phase_shifts_the_fins_in_arc_length(case: CurveCase) -> None:
    reference = refgeom.ref_curve_for(case)
    phase = 0.3
    section = make_section(case, twist="straight", twist_angle=0.0, phase=phase)
    fins = refgeom.measure_fins(
        section.wall_polygon(0.0, DS_POLYGON), reference, height=FIN_HEIGHT
    )
    centres = np.array([fin.centre_s for fin in fins])
    expected = refgeom.fin_shift(phase, reference.perimeter)
    pitch = reference.perimeter / N_FIN
    assert (
        np.abs(refgeom.centred_modulo(centres - expected, pitch)).max()
        < ATOL_FIN_POSITION
    )


@pytest.mark.unit
@pytest.mark.parametrize("twist", TWIST_LAWS)
def test_circle_wall_polygon_is_the_x_zero_polygon_rotated(twist: str) -> None:
    case = CURVE_CASES[0]
    section = make_section(case, twist=twist, twist_angle=TWIST_ANGLE, length=L_ALT16)
    at_zero = refgeom.open_polygon(
        np.asarray(section.wall_polygon(0.0, DS_POLYGON), float)
    )
    for x in TWIST_STATIONS[1:]:
        theta = refgeom.theta_reference(float(x), twist, TWIST_ANGLE, L_ALT16)
        rotated = refgeom.rotate(at_zero, theta)
        actual = refgeom.open_polygon(
            np.asarray(section.wall_polygon(float(x), DS_POLYGON), float)
        )
        distance = refgeom.polygon_distance(rotated, actual)
        assert distance < ATOL_ROTATED_POLYGON, (
            f"the circle's wall polygon at x = {x:.4f} deviates by {distance:.2e} D_h from the x = 0 polygon rotated by theta = {theta:.6f} rad."
        )


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_rounded_fin_corners_perturb_the_fluid_area_only_locally(
    case: CurveCase,
) -> None:
    radius = 0.1 * FIN_HEIGHT
    sharp = make_section(case, corner_radius=0.0)
    rounded = make_section(case, corner_radius=radius)
    polygon = np.asarray(rounded.wall_polygon(0.0, DS_POLYGON), dtype=float)
    assert refgeom.signed_area(polygon) > 0.0
    bound = 16.0 * N_FIN * radius**2
    assert abs(rounded.fluid_area(0.0) - sharp.fluid_area(0.0)) < bound


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_wall_polygon_is_deterministic(case: CurveCase) -> None:
    first = make_section(case)
    second = make_section(case)
    poly_a = np.asarray(first.wall_polygon(1.234, DS_POLYGON), dtype=float)
    poly_b = np.asarray(second.wall_polygon(1.234, DS_POLYGON), dtype=float)
    assert poly_a.shape == poly_b.shape
    assert np.array_equal(poly_a, poly_b), "wall_polygon is not reproducible."


@pytest.mark.unit
@pytest.mark.parametrize("case", CURVE_CASES, ids=CURVE_IDS)
def test_derived_quantities_are_deterministic(case: CurveCase) -> None:
    first, second = (make_section(case), make_section(case))
    assert first.fluid_area(2.5) == second.fluid_area(2.5)
    assert first.wetted_perimeter(2.5) == second.wetted_perimeter(2.5)
    assert first.curve.area == second.curve.area
