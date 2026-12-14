"""Unpolarized np total cross section from a partial-wave sum."""

from math import pi

import numpy as np
from scipy.linalg import block_diag

import prepare as nn
import semilocal

# Nearest reported energies to EKM Eq. (7.34). The measurements never enter a fit.
# Abfalterer et al., EXFOR 13753032, 1-H-1(N,TOT),,SIG.
ENERGIES_MEV = np.array([49.15, 97.03, 144.8, 199.4])
# (J, spin, coupled) -> short-range coefficients in the fit. Use the same
# isovector contacts as for pp, but np masses and pion exchange, without Coulomb.
CONTACTS = {
    (0, 0, False): "np_s0",
    (0, 1, False): "pp_p0",
    (1, 0, False): "np_p1",
    (1, 1, False): "pp_p1",
    (1, 1, True): "np_s1",
    (2, 0, False): "pp_d2",
    (2, 1, False): "np_d2",
    (2, 1, True): "pp_p2",
    (3, 1, True): "np_d3",
}


def response(order, radius_fm, total_j=14, energies=ENERGIES_MEV, n=130, upper=3.0):
    """The spin average gives π/k². Each eigenphase contributes (2J+1)sin²δ."""
    q, w = nn.nodes(n, upper)
    mass, momenta = nn.kinematics("np", energies / 1000)
    p = np.r_[q, momenta]
    regulator = 100 * np.exp(-((p * radius_fm / (2 * nn.HBARC)) ** 2))
    basis = {
        key: block_diag(*(regulator[:, None] * p[:, None] ** ls for ls in powers))
        for key, powers in nn.BASIS.items()
    }
    # ℏc in GeV fm. 1 fm² = 10 mb.
    result = {"unit": 10 * pi * (nn.HBARC / momenta) ** 2, "outer": np.zeros(len(momenta))}
    for tau in (-3, 1):
        waves = semilocal.partial_waves(p, "np", mass, tau, order, radius_fm, total_j=total_j)
        for key, potential in waves.items():
            J, _, coupled = key
            name = CONTACTS.get(key)
            count = 2 if coupled else 1
            rows = []
            for i, k in enumerate(momenta):
                indices = np.concatenate([np.r_[:n, n + i] + j * len(p) for j in range(count)])
                v = potential[np.ix_(indices, indices)]
                on = np.arange(n, len(v), n + 1)
                g = np.tile(nn.propagator(q, w, k, mass, True, upper), count)
                scale = k * mass / (16 * pi**2)
                if name:
                    b = basis[name[3:]][indices]
                    rows.append((*nn.reduce_system(k, v, b, g, on, scale, None, False), None))
                else:
                    K = -scale * np.linalg.solve(np.eye(len(g)) - v * g, v[:, on])[on]
                    t = np.linalg.eigvalsh(K)
                    result["outer"][i] += (2 * J + 1) * np.sum(t**2 / (1 + t**2))
            if name:
                result[name] = nn.response(name, rows)["weights"]
    return result


def total(blocks, response, params):
    """Check the spin sum using the eigenvalues of each real reaction matrix."""
    out = response["outer"].copy()
    for (J, _, coupled), name in CONTACTS.items():
        terms = blocks[name]["terms"] - 1
        physical = np.r_[1, params[name]][terms].prod(axis=0)
        rows = (response[name] @ physical).reshape(-1, out.size)
        if coupled:
            k = rows[[1, 2, 2, 3]].T.reshape(-1, 2, 2)
            t = np.linalg.eigvalsh(k) / rows[0, :, None]
        else:
            t = (rows[1] / rows[0])[:, None]
        out += (2 * J + 1) * np.sum(t**2 / (1 + t**2), axis=1)
    return response["unit"] * out
