"""Long-range part of the EGM interaction, arXiv:nucl-th/0405048, §§2.3–2.4.

Momenta and masses are in GeV. This calculation has no fitted parameters.
"""

from math import pi, sqrt

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre, roots_legendre

HBARC = 0.19732698  # GeV fm

# EGM §5, third cutoff pair in Eq. (5.1).
MP, MN = 0.9382720, 0.9395653
M0, MC = 0.1349766, 0.1395702
M = (M0 + 2 * MC) / 3
F = 0.0924
CUTOFF, SPECTRAL = 0.450, 0.700
# EGM §5 specifies 1.29 for one-pion exchange. The same value throughout
# reproduces the four Table 2 singlet predictions (see two-nucleon.flatppl).
GA = 1.29


def nodes(n, upper=1.0):
    x, w = roots_legendre(n)
    return (x + 1) * (upper / 2), w * (upper / 2)


def dispersion(s, spectral):
    """Subtracted spectral integrals, Eqs. (2.19)–(2.22). Here s = q²."""
    couplings = (3.06, -3.27, 0.45, -5.65)
    y, dy = nodes(80)
    mu = 2 * M + (spectral - 2 * M) * y**2
    dmu = 2 * (spectral - 2 * M) * y * dy
    rho_c, eta_c, rho_s, eta_s = two_loop(mu, M, GA**2, couplings)
    # rho_T = rho_S / mu², and analogously for eta_T.
    kernel = (2 / pi * dmu / mu**5) / (s[:, None] + mu**2)
    return (
        -(s**3) * (kernel @ rho_c),
        -(s**3) * (kernel @ eta_c),
        s**2 * (kernel @ rho_s),
        s**2 * (kernel @ eta_s),
    )


def two_loop(mu, M, a, couplings):
    """Spectral functions common to EGM (2.20) and EKM (2.12). Here a = g_A²."""
    d12, d3, d5, d145 = couplings
    b = M**2
    r = np.sqrt(mu**2 - 4 * b) / 2
    t2 = mu**2 - 2 * b
    log = np.log((mu + 2 * M) / (mu - 2 * M))

    x, dx = nodes(48)
    z = r[:, None] * x / M
    j = (1 - (1 + z**2) ** 1.5 * np.arcsinh(z) / z) / z**2
    j[z < 1e-4] = -4 / 3
    j1, j2 = j @ dx, j @ (x**2 * dx)

    rho_c = (
        -3
        * a**2
        * t2
        / (pi * mu * (4 * F) ** 6)
        * ((b - 2 * mu**2) * (2 * M - t2 * log / (2 * mu)) - 4 * a * M * t2)
    )
    eta_s = -(a**2) * r**2 * 4 / (pi * (4 * F) ** 6) * (-(r**2) * log + (1 + 2 * a) * mu * M)
    loop = (8 * pi * F**2) ** 3
    rho_s = -a * r**3 * mu * (d145 / (8 * F**4 * pi) - 2 * a**2 / loop * (1 / 9 - j1 + j2))

    # The five contributions to the isovector central spectral function.
    h = 2 * (a - 1) * r**2 - 3 * a * t2
    eta_c = r * h / (6 * F**4 * mu * pi) * (t2 * d12 / 4 - b * d5)
    eta_c += r**3 / (60 * F**4 * mu * pi) * (6 * (a - 1) * r**2 - 5 * a * t2) * d3
    eta_c -= (
        np.arcsinh(r / M)
        / (92160 * F**6 * mu**2 * pi**3)
        * (
            -320 * (1 + 2 * a) ** 2 * b**3
            + 240 * (1 + 6 * a + 8 * a**2) * b**2 * mu**2
            - 60 * a * (8 + 15 * a) * b * mu**4
            + (-4 + 29 * a + 122 * a**2 + 3 * a**3) * mu**6
        )
    )
    eta_c -= (
        r
        / (2700 * mu * loop)
        * (
            -16 * (171 + 2 * a * (1 + a) * (327 + 49 * a)) * b**2
            + 4 * (-73 + 1748 * a + 2549 * a**2 + 726 * a**3) * b * mu**2
            - (-64 + 389 * a + 1782 * a**2 + 1093 * a**3) * mu**4
        )
    )
    eta_c += 2 * r / (3 * mu * loop) * (a**3 * t2**2 * j1 - 2 * a**2 * (2 * a - 1) * r**2 * t2 * j2)

    return rho_c, eta_c, rho_s, eta_s


def two_pion(q, mass, tau, spectral, historical):
    """Central, tensor and spin-orbit coefficients in the basis of Appendix B."""
    a, b, s = GA**2, M**2, q**2
    c1, c2, c3, c4 = -0.81, 3.28, -3.40, 3.40
    w2, u = s + 4 * b, s + 2 * b
    # Eqs. (2.16)–(2.17). The logarithm in L is twice atanh.
    L = np.sqrt(w2) / q * np.arctanh(q * sqrt(1 - 4 * b / spectral**2) / np.sqrt(w2))
    A = np.arctan(q * (spectral - 2 * M) / (s + 2 * spectral * M)) / (2 * q)
    vc, wc, vt, wt = dispersion(s, spectral)
    # NLO and NNLO, Eqs. (2.14)–(2.15).
    wc -= (
        L
        / (384 * pi**2 * F**4)
        * (4 * b * (5 * a**2 - 4 * a - 1) + s * (23 * a**2 - 10 * a - 1) + 48 * a**2 * b**2 / w2)
    )
    vt -= 3 * a**2 * L / (64 * pi**2 * F**4)
    vc -= 3 * a / (16 * pi * F**4) * (2 * b * (2 * c1 - c3) - c3 * s) * u * A
    wt -= a * c4 * w2 * A / (32 * pi * F**4)
    # N³LO bubble and recoil terms, Eqs. (2.18), (2.23).
    vc += (
        3
        * L
        / (16 * pi**2 * F**4)
        * ((c2 * w2 / 6 + c3 * u - 4 * c1 * b) ** 2 + c2**2 * w2**2 / 45)
    )
    wt += c4**2 * w2 * L / (96 * pi**2 * F**4)
    recoil = a / (512 * pi * mass * F**4)
    vc += 3 * a * recoil * (2 * M**5 / w2 - 3 * (4 * b * b - s * s) * A)
    wc += 4 * recoil * (3 * a * M**5 / w2 - (4 * b + 2 * s - a * (7 * b + 4.5 * s)) * u * A)
    # EKM (2015), Eq. (2.19) and footnote 3: https://arxiv.org/pdf/1412.0142#page=7
    # V_T carries g_A^4. Replaying EGM Table 2 also needs the 2005 polynomial
    # in W_T. For the new fit use both corrections from 2015.
    vt += 9 * a * recoil * (4 * b + 1.5 * s) * A
    polynomial = 8 * b + 2.5 * s if historical else 4 * b + 1.5 * s
    wt -= 2 * recoil * (8 * b + 2 * s - a * polynomial) * A
    vls = -24 * a * recoil * u * A
    wls = -8 * (1 - a) * recoil * w2 * A
    # B.1 uses i (k × q) / 2 in place of i (q × k) in Eq. (2.8).
    return np.column_stack((vc + tau * wc, vt + tau * wt, -2 * (vls + tau * wls)))


def partial_waves(p, pair, mass, tau, cutoff, spectral, *, historical):
    """Project the potential at all grid and on-shell momenta, Eqs. (B.2)–(B.3)."""
    z, w = roots_legendre(64)
    row, col = p[:, None, None], p[None, :, None]
    h, r = row**2 + col**2, row * col
    s = h - 2 * r * z
    # Interpolate only the scalar coefficient functions, before projection.
    q = np.linspace(1e-10, 2 * p.max(), 2401)
    coeff = CubicSpline(q, two_pion(q, mass, tau, spectral, historical))
    central, tensor, spin_orbit = np.moveaxis(coeff(np.sqrt(s)), -1, 0)
    spin = -s * tensor
    # One-pion exchange, Eqs. (2.13), (2.46) and §5.
    pole = 1 / (s + M0**2)
    if pair == "np":
        pole = 2 / (s + MC**2) - pole if tau == 1 else -3 / (s + M**2)
    tensor -= (GA / (2 * F)) ** 2 * (1 - h / (2 * mass**2)) * pole

    leg = [eval_legendre(j, z) for j in range(5)]
    f = np.exp(-((p / cutoff) ** 6))  # Eqs. (2.28)–(2.29)

    def project(values):
        return 2 * pi * np.outer(f, f) * (values @ w)

    def singlet(j):
        return project((central - 3 * spin - s * tensor) * leg[j])

    def triplet(j):
        return project(
            (central + spin + 2 * r * z * spin_orbit + (h + 2 * r * z) * tensor) * leg[j]
            - r * (spin_orbit + 2 * tensor) * (leg[j - 1] + leg[j + 1])
        )

    def diagonal(j, sign):
        factor = sign / (2 * j + 1)
        return project(
            r * (-spin_orbit + 2 * factor * tensor) * leg[j]
            + (central + spin + r * z * spin_orbit - factor * h * tensor) * leg[j + sign]
        )

    def coupled(j):
        mix = project(
            sqrt(j * (j + 1))
            / (2 * j + 1)
            * tensor
            * (-4 * r * leg[j] + 2 * row**2 * leg[j - 1] + 2 * col**2 * leg[j + 1])
        )
        return np.block([[diagonal(j, -1), mix.T], [mix, diagonal(j, 1)]])

    if tau == -3:
        return {"s1": coupled(1), "p1": singlet(1), "d2": triplet(2), "d3": coupled(3)}
    waves = {"s0": singlet(0)}
    if pair == "pp":
        waves.update(p0=diagonal(0, 1), p1=triplet(1), p2=coupled(2), d2=singlet(2))
    return waves
