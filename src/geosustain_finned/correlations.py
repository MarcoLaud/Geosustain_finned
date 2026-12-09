"""Analytical duct solutions and the Hidman et al. circular-pipe reference."""

from __future__ import annotations

import math

TRANSITION_LOW = 1700.0

TRANSITION_HIGH = 2300.0

NU_LAMINAR_DNS = 6.0


def blend_weight(reynolds: float) -> float:
    span = TRANSITION_HIGH - TRANSITION_LOW
    return 1.0 / (
        1.0 + math.exp(-5.0 * ((float(reynolds) - TRANSITION_LOW) / span - 0.5))
    )


def f_reg_hidman(reynolds: float) -> float:
    reynolds = float(reynolds)
    weight = blend_weight(reynolds)
    laminar = 64.0 / reynolds
    turbulent = (-1.8 * math.log10(6.9 / reynolds)) ** (-2.0)
    return (1.0 - weight) * laminar + weight * turbulent


def nu_reg_hidman(
    reynolds: float, prandtl: float, nu_lam: float = NU_LAMINAR_DNS
) -> float:
    reynolds, prandtl = (float(reynolds), float(prandtl))
    if reynolds <= TRANSITION_LOW:
        branch = 5.5e-07 * reynolds**1.77 * prandtl**0.5
    else:
        branch = 0.86 * (reynolds - 1699.0) ** 0.39 * prandtl**0.32
    return math.sqrt(float(nu_lam) ** 2 + branch * branch)


def ellipse_perimeter(a: float, b: float) -> float:
    """Exact perimeter ``4 a E(1 - b^2/a^2)`` of the ellipse with semi-axes ``a``, ``b``."""
    major, minor = (max(float(a), float(b)), min(float(a), float(b)))
    if minor <= 0.0:
        raise ValueError(f"semi-axes must be positive, got a = {a!r}, b = {b!r}")
    ratio = minor / major
    m = (1.0 - ratio) * (1.0 + ratio)
    an, bn = (1.0, ratio)
    weight, total = (0.5, 0.5 * m)
    for _ in range(64):
        cn = 0.5 * (an - bn)
        an, bn = (0.5 * (an + bn), math.sqrt(an * bn))
        weight *= 2.0
        total += weight * cn * cn
        if cn * cn <= 1e-34:
            break
    complete_k = math.pi / (2.0 * an)
    return 4.0 * major * complete_k * (1.0 - total)


def _laminar_ellipse_shape(a: float, b: float) -> float:
    """``D_h^2 (a^2 + b^2) / (a^2 b^2)``, with ``D_h = 4 pi a b / P`` (exact perimeter)."""
    a, b = (float(a), float(b))
    d_h = 4.0 * math.pi * a * b / ellipse_perimeter(a, b)
    return d_h * d_h * (a * a + b * b) / (a * a * b * b)


def fRe_laminar_ellipse(a: float, b: float) -> float:
    """``f Re = 8 D_h^2 (a^2 + b^2) / (a^2 b^2)`` of fully developed laminar flow."""
    return 8.0 * _laminar_ellipse_shape(a, b)


def nu_laminar_ellipse(a: float, b: float) -> float:
    """Uniform-sink ``Nu = 3 D_h^2 (a^2 + b^2) / (4 a^2 b^2)`` (constant ``T_w``)."""
    return 0.75 * _laminar_ellipse_shape(a, b)
