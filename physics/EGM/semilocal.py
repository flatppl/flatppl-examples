"""Semilocal chiral interaction of Epelbaum, Krebs and Meißner (EKM).

Use GeV, GeV⁻¹ and the spin convention of arXiv:1412.0142, Eq. (2.5).
Only the pion exchange acts locally. Apply the Gaussian contact regulator
in the momentum basis in prepare.py.
"""

from math import pi, sqrt

import numpy as np
from scipy.special import spherical_jn

from pion_exchange import HBARC, F, nodes, two_loop

M, M0, MC = 0.13803, 0.13498, 0.13957
GA, GPI = 1.267, 1.29

# Pion–nucleon constants from arXiv:1412.4623, Table I.
C4 = (-0.81, 3.28, -4.69, 3.40)
D4 = (3.06, -3.27, 0.45, -5.65)
C5 = (-0.75, 3.49, -4.77, 3.34)
D5 = (6.21, -6.83, 0.78, -12.02)


def fifth_order(mu):
    """Two-loop spectra of Entem et al., arXiv:1411.5335, Eqs. (2.12)–(2.18).

    Use the pion–nucleon constants of EKM, arXiv:1412.4623, Table I.
    Their calculation omits the short-range three-pion terms.
    """
    c1, c2, c3, c4 = C5
    e14, e17 = 1.52, -0.37
    a = GA**2
    u = mu / M
    v = u**2
    z = np.sqrt(v - 4)
    B = np.arccosh(u / 2)
    L = np.log((u + 2) / (u - 2))
    h = M**5 / ((4 * F) ** 6 * pi**2)
    f = 24 * c1 + c2 * (v - 4) + 6 * c3 * (v - 2)
    # Class (a), Eqs. (2.12)–(2.14).
    k = 4 * c1 + c3 * (v - 2)
    vc = -h * (
        a * z * (5 - 2 * v - 2 / v) * f * L
        + 8 / u * (3 * k * (4 * a**2 * v - 10 * a**2 + 1) + c2 * (6 * a**2 * v - 10 * a**2 - 3)) * B
        + z
        * (
            3 * (2 - v) * k
            + c2 * (7 * v - 6 - v**2)
            + 4 * a / u * (2 * v - 1) * (4 * (6 * c1 - c2 - 3 * c3) + (c2 + 6 * c3) * v)
            + 4
            * a**2
            * (
                32 / (u + 2) * (2 * c1 + c3)
                + 64 / (3 * u) * (6 * c1 + c2 - 3 * c3)
                + 14 * c3
                - 5 * c2
                - 92 * c1
                + 8 * u / 3 * (18 * c3 - 5 * c2)
                + v / 6 * (36 * c1 + 13 * c2 - 156 * c3)
                + v**2 / 6 * (2 * c2 + 9 * c3)
            )
        )
    )
    ws = (
        c4
        * a
        * h
        * (8 * a * u * (5 - v) * B + z**5 * L / 3 + z / 3 * (a * (30 * u - u**3 - 64) - 4 * v + 16))
    )

    # Class (b), Eqs. (2.15)–(2.18). V_S = μ² V_T on this cut.
    vs = a**2 * h * (c3 - c4) * u * (z * (u**3 - 30 * u + 64) + 24 * (v - 5) * B)
    ws += (
        a
        * h
        * (4 - v)
        * (
            c4 / 3 * (z * (2 * v - 8) * B + 4 * u * (2 + 9 * a) - 5 * u**3 / 3)
            + 2 * e17 * (8 * pi * F) ** 2 * (u**3 - 2 * u)
        )
    )
    vc += (
        a
        * h
        * (v - 2)
        * (1 / v - 2)
        * (2 * z * f * B + u * (c2 * (8 - 5 * v / 3) + 6 * c3 * (2 - v) - 24 * c1))
    )
    vc += 3 * a * M**5 / ((2 * F) ** 4 * u) * (2 - v) ** 3 * e14
    wc = -64 * c1 * h * ((3 * a + 1) / 8 * z * (2 - v) + ((3 * a + 1) / u - 2 * a * u) * B)
    wc -= (
        64
        * c2
        * h
        * (z / 96 * (7 * v - 6 - v**2 + a * (5 * v - 6 - 2 * v**2)) + (a * v - 1 - a) / (4 * u) * B)
    )
    g = 114 - 512 / u + 368 * u - 169 * v + 7 * v**2 + 192 / (u + 2)
    wc -= (
        c3
        * h
        * (
            2
            * z
            / 9
            * (3 * (7 * v - 6 - v**2) + 4 * a * (32 / u - 12 - 20 * u + 7 * v - v**2) + a**2 * g)
            + 16 / (3 * u) * (a**2 * (6 * v**2 - 30 * v + 35) + a * (6 * v - 8) - 3) * B
        )
    )
    wc -= (
        c4
        * a
        * h
        * (
            2 * z / 9 * (30 - 128 / u + 80 * u - 13 * v - 2 * v**2 - a * g)
            + 16 / (3 * u) * (5 - 3 * v + a * (30 * v - 35 - 6 * v**2)) * B
        )
    )
    return vc, wc, vs / mu**2, ws / mu**2


def static(mu, order):
    """Spectral functions for central and tensor exchange, Eqs. (2.6)–(2.12)."""
    c1, c2, c3, c4 = C5 if order == 5 else C4
    # Imaginary parts on the two-pion cut q = 0⁺ − iμ.
    s, b = -(mu**2), M**2
    w, u = 4 * b + s, 2 * b + s
    L = -pi * np.sqrt(-w) / (2 * mu)
    A = pi / (4 * mu)
    a = GA**2
    vc = wc = vt = wt = 0
    if order >= 4:
        vc, wc, vs, ws = two_loop(mu, M, a, D5 if order == 5 else D4)
        vt, wt = vs / mu**2, ws / mu**2
    # Eq. (4.28) shifts the axial coupling in the leading two-pion
    # exchange at fourth order and also in the Q³ terms at fifth order.
    g = GPI**2 if order >= 4 else GA**2
    wc -= (
        L
        / (384 * pi**2 * F**4)
        * (4 * b * (5 * g**2 - 4 * g - 1) + s * (23 * g**2 - 10 * g - 1) + 48 * g**2 * b**2 / w)
    )
    vt -= 3 * g**2 * L / (64 * pi**2 * F**4)
    if order == 2:
        return vc, wc, vt, wt
    if order == 5:
        a = g
    vc -= 3 * a * A / (16 * pi * F**4) * (2 * b * (2 * c1 - c3) - c3 * s) * u
    wt -= a * c4 * w * A / (32 * pi * F**4)
    if order == 3:
        return vc, wc, vt, wt
    vc += (
        3 * L / (16 * pi**2 * F**4) * ((c2 * w / 6 + c3 * u - 4 * c1 * b) ** 2 + c2**2 * w**2 / 45)
    )
    wt += c4**2 * w * L / (96 * pi**2 * F**4)
    if order == 5:
        cv, cw, tv, tw = fifth_order(mu)
        return vc + cv, wc + cw, vt + tv, wt + tw
    return vc, wc, vt, wt


def recoil(mu, mass, order):
    """Recoil terms in the nonrelativistic equation, Eqs. (2.19) and (2.22)."""
    c1, c2, c3, c4 = C5 if order == 5 else C4
    a, b, s = GA**2, M**2, -(mu**2)
    w, u = 4 * b + s, 2 * b + s
    A = pi / (4 * mu)
    h = a / (512 * pi * mass * F**4)
    vc = 3 * a * h * (u**2 - 3 * (4 * b**2 - s**2)) * A
    wc = -4 * h * ((4 * b + 2 * s - a * (7 * b + 4.5 * s)) * u + a * u**2 / 2) * A
    # The squared one-pion term is transverse, so V_S = −q² V_T.
    vt = a * h * (9 * (4 * b + 1.5 * s) - 1.5 * w) * A
    wt = -2 * h * (8 * b + 2 * s - a * (4 * b + 1.5 * s) - a * w / 2) * A
    vls = -24 * a * h * u * A
    wls = -8 * (1 - a) * h * w * A

    # EKM §II also retains the c_i/m terms. Entem et al., Eqs. (2.19)–(2.23),
    # arXiv:1411.5335. Their spin-orbit operator is −1/2 times ours.
    L = -pi * np.sqrt(-w) / (2 * mu)
    t = L / (pi**2 * mass * F**4)
    vc += (
        a
        * t
        / 32
        * (
            (6 * c3 - c2) * s**2
            + 4 * (3 * c3 - c2 - 6 * c1) * s * b
            + 6 * (2 * c3 - c2) * b**2
            - 24 * (2 * c1 + c3) * b**3 / w
        )
    )
    wc -= c4 * t / 192 * (a * (8 * b + 5 * s) + w) * s
    wt += c4 * t / 192 * (w - a * (16 * b + 7 * s))
    vls -= c2 * a * t * w / 16
    wls += c4 * t / 96 * (a * (8 * b + 5 * s) + w)
    # The 1/(q² + 4M²) terms in (2.19) give a separate Yukawa potential.
    pole = 6 * a * h * M**5
    return vc, wc, vt, wt, vls, wls, pole


def radial(r, pair, mass, tau, order):
    """Central, spin, tensor and L·S strengths in coordinate space."""
    # The square-root change removes the threshold singularity in L/w².
    t, dt = nodes(132)
    mu = 2 * M + (t / (1 - t)) ** 2
    dmu = 2 * t * dt / (1 - t) ** 3
    x = np.outer(r, mu)
    yukawa = np.exp(-x) * (mu * dmu) / (2 * pi**2 * r[:, None])
    tensor = -yukawa * (x**2 + 3 * x + 3) / (3 * r[:, None] ** 2)
    orbit = -2 * yukawa * (1 + x) / r[:, None] ** 2

    def transform(c, t):
        return yukawa @ c, yukawa @ (2 * mu**2 * t / 3), tensor @ t

    central = spin = mix = np.zeros_like(r)
    if order >= 2:
        vc, wc, vt, wt = static(mu, order)
        central, spin, mix = transform(vc + tau * wc, vt + tau * wt)

    def one_pion(m):
        x = r * m
        coupling = GA if order == 0 else GPI
        u = (coupling / (2 * F)) ** 2 * np.exp(-x) / (12 * pi * r**3)
        return u * x**2, u * (x**2 + 3 * x + 3)

    # Eq. (2.3) keeps both pion masses, also in the isoscalar channel.
    os, ot = one_pion(M0)
    if pair == "np":
        cs, ct = one_pion(MC)
        os, ot = (1 + tau) * cs - os, (1 + tau) * ct - ot
    if order < 4:
        return (central, spin + os, mix + ot), (0, 0, 0, 0)
    vc, wc, vt, wt, vls, wls, pole = recoil(mu, mass, order)
    c, s, t = transform(vc + tau * wc, vt + tau * wt)
    c += pole * (1 + 2 * tau) * np.exp(-2 * M * r) / (4 * pi * r)
    return (central, spin + os, mix + ot), (c, s, t, orbit @ (vls + tau * wls))


def partial_waves(p, pair, mass, tau, order, radius_fm=0.9, *, total_j=None):
    """Project the local potential onto spin-angular waves with spherical Bessel functions."""
    r, dr = nodes(340, 165.0)
    weight = (4 * pi * r) ** 2 * dr * (-np.expm1(-((r * HBARC / radius_fm) ** 2))) ** 6
    (c, s, t), (dc, ds, dt, ls) = radial(r, pair, mass, tau, order)
    j = [spherical_jn(l, np.outer(p, r)) for l in range(total_j + 2 if total_j else 5)]
    # Eq. (2.23) acts on the static pion exchange on both external legs.
    half = mass / (2 * np.hypot(mass, p))
    factor = half[:, None] + half if order >= 4 else 1.0

    def project(l1, l2, radial_strength):
        return factor * ((j[l1] * weight * radial_strength) @ j[l2].T)

    def diagonal(l, spin, tensor, orbit):
        return project(
            l, l, (c + spin * s + tensor * t) + (dc + spin * ds + tensor * dt + orbit * ls)
        )

    def coupled(J):
        den = 2 * J + 1
        lo = diagonal(J - 1, 1, -2 * (J - 1) / den, J - 1)
        hi = diagonal(J + 1, 1, -2 * (J + 2) / den, -J - 2)
        # The two orbital angular momenta differ by two, hence i² = −1.
        off = -6 * sqrt(J * (J + 1)) / den * project(J - 1, J + 1, t + dt)
        return np.block([[lo, off], [off.T, hi]])

    if total_j is not None:
        # Sum over both isospins for an unpolarized np beam. Keys are
        # (total angular momentum, spin, coupled). Pauli symmetry fixes T.
        waves = {}
        for J in range(total_j + 1):
            if (J % 2 == 0) == (tau == 1):
                waves[J, 0, False] = diagonal(J, -3, 0, 0)
                if J:
                    waves[J, 1, True] = coupled(J)
                else:
                    waves[0, 1, False] = diagonal(1, 1, -4, -2)
            elif J:
                waves[J, 1, False] = diagonal(J, 1, 2, -1)
        return waves
    if pair != "pp" and tau == 1:
        return {"s0": diagonal(0, -3, 0, 0)}
    if tau == -3:
        return {
            "s1": coupled(1),
            "p1": diagonal(1, -3, 0, 0),
            "d2": diagonal(2, 1, 2, -1),
            "d3": coupled(3),
        }
    return {
        "s0": diagonal(0, -3, 0, 0),
        "p0": diagonal(1, 1, -4, -2),
        "p1": diagonal(1, 1, 2, -1),
        "p2": coupled(2),
        "d2": diagonal(2, -3, 0, 0),
    }
