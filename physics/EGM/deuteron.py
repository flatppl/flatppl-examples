"""Reduce the EKM bound-state equation to the five triplet contact form factors."""

from math import pi, sqrt

import numpy as np
from scipy.linalg import block_diag
from scipy.special import spherical_jn

import prepare as nn
import semilocal

# EKM, arXiv:1412.0142, Table V and (A.4). Energies and momenta in GeV.
BINDING = 0.002224575
MASS = 2 * nn.MP * nn.MN / (nn.MP + nn.MN)
MD = nn.MP + nn.MN - BINDING
KAPPA2 = ((nn.MP + nn.MN) ** 2 - MD**2) * (MD**2 - (nn.MP - nn.MN) ** 2) / (4 * MD**2)


def hamiltonian(order, radius_fm, n=330, upper=4.2):
    """Symmetric momentum grid. The full Hamiltonian is H + B C Bᵀ."""
    q, dq = nn.nodes(n, upper)
    weight = q * np.sqrt(dq)
    measure = np.tile(weight, 2) / (2 * pi) ** 1.5
    potential = semilocal.partial_waves(q, "np", MASS, -3, order, radius_fm)["s1"]
    h = np.diag(np.tile(q**2 / MASS, 2)) + measure[:, None] * potential * measure
    f = 100 * np.exp(-((q * radius_fm / (2 * nn.HBARC)) ** 2))
    basis = block_diag(*(f[:, None] * q[:, None] ** ls for ls in nn.BASIS["s1"]))
    return q, weight, h, measure[:, None] * basis


def pole(order, radius_fm, terms):
    """Fix the pole by solving for C̃₃S₁, linear in det(I − C G).

    Write C = C' + c e₀ e₀ᵀ and G = Bᵀ (E − H)⁻¹ B. With A = I − C' G,
    the contact amplitudes are proportional to adj(A) e₀. Cramer's rule
    gives each of the five polynomials in the same basis as the phases.
    """
    q, weight, h, basis = hamiltonian(order, radius_fm)
    waves = -np.linalg.solve(h + np.eye(len(h)) * (KAPPA2 / MASS), basis)
    g = basis.T @ waves
    labels = np.array(nn.CONTACT["s1"])
    labels[0, 0] = 0
    # Subtract column 0 of G from column j. The determinant difference
    # replaces column j of A by e₀, except for j=0 where it does so directly.
    matrices = np.stack([g] + [g - np.outer(g[:, 0], unit) for unit in np.eye(5)])
    minors = nn.determinant(labels, matrices)
    coefs = np.zeros((6, terms.shape[1]))
    for i, column in enumerate(terms.T):
        key = tuple(x - 1 for x in column if x > 1)
        if key in minors:
            coefs[:, i] = minors[key]
    det, modes = coefs[0], coefs[1:]
    modes[1:] -= det
    coupling = np.stack([det, g[0] @ modes])

    # EGM, arXiv:nucl-th/0405048, §4. Use the same signed Fourier basis
    # as semilocal.coupled. Transform once, then retain only quadratic forms.
    r, dr = nn.nodes(500, 48.0)
    x = np.outer(r / nn.HBARC, q)
    factor = sqrt(2 / (pi * nn.HBARC)) * r[:, None] / nn.HBARC
    s, d = np.split(waves, 2)
    u = factor * (spherical_jn(0, x) @ (weight[:, None] * s))
    w = -factor * (spherical_jn(2, x) @ (weight[:, None] * d))
    moment = (dr * r**2)[:, None]
    radius2 = (u.T @ (moment * u) + w.T @ (moment * w)) / 4
    quadrupole = w.T @ (moment * (sqrt(8) * u - w)) / 20
    # Project onto the asymptotic free solutions beyond the pion tail.
    tail = (r > 17) & (r < 21)
    kr = sqrt(KAPPA2) * r[tail, None] / nn.HBARC
    return {
        "coupling": coupling,
        "modes": modes,
        "norm": waves.T @ waves,
        "d_weight": d.T @ d,
        "radius2": radius2,
        "quadrupole": quadrupole,
        "s_tail": (u[tail] * np.exp(kr)).mean(axis=0),
        "d_tail": (w[tail] * np.exp(kr) / (1 + 3 / kr + 3 / kr**2)).mean(axis=0),
    }
