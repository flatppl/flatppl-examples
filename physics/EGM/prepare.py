"""Build the energy-dependent coefficients of the scattering problem.

Run `python prepare.py` with NumPy, SciPy and mpmath to rebuild response.json.
A local least-squares fit sets the sampling coordinates. The FlatPPL model
evaluates the nonlinear scattering prediction at each draw.
"""

import json
from functools import cache, partial
from itertools import combinations, product
from math import atanh, pi, sqrt
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import least_squares
from scipy.special import spherical_jn, spherical_yn

import semilocal
from pion_exchange import CUTOFF, HBARC, MN, MP, SPECTRAL, F, nodes, partial_waves

ALPHA = 1 / 137.035999
RADIUS = 12 / HBARC
MAX_P = 1.3  # GeV. The regulator at this point is below 10^-250.
# Stoks et al. (1993), Tables IV–V. https://nn-online.org/eprints/pdf/93.03.pdf
HERE = Path(__file__).parent
PWA = dict(
    zip(
        (HERE / "nijmegen.wsv").read_text().splitlines()[0].split(),
        np.loadtxt(HERE / "nijmegen.wsv", skiprows=1).T,
        strict=True,
    )
)
ENERGIES = PWA["lab_mev"] / 1000
BASIS = {
    "s0": [(0, 2, 4)],
    "s1": [(0, 2, 4), (2, 4)],
    "p0": [(1, 3)],
    "p1": [(1, 3)],
    "p2": [(1, 3), (3,)],
    "d2": [(2,)],
    "d3": [(2,), ()],
}


def kinematics(pair, energies=ENERGIES):
    """Twice the reduced mass and centre-of-mass momenta, Appendix A."""
    if pair == "pp":
        return MP, np.sqrt(MP * energies / 2)
    if pair == "nn":
        return MN, np.array([0.0])
    k2 = MP**2 * energies * (energies + 2 * MN) / ((MP + MN) ** 2 + 2 * MP * energies)
    return 2 * MP * MN / (MP + MN), np.sqrt(k2)


def propagator(q, w, k, mass, nonrelativistic, upper=MAX_P):
    """Real principal value of Eq. (3.1), or Eq. (3.12) for protons.

    Subtract the numerator at q=k before quadrature. The last entry
    integrates this constant analytically and restores the subtraction.
    """
    energy = mass if nonrelativistic else np.hypot(mass, k)
    factor = mass if nonrelativistic else (np.hypot(mass, q) + energy) / 2
    weights = w / (k * k - q * q)
    residual = k * energy * (atanh(k / upper) - k * weights.sum())
    return np.r_[weights * q * q * factor, residual] / (2 * pi) ** 3


def coulomb_matrix(p, ell):
    """Coulomb interaction inside the matching radius, Appendix C."""
    r, dr = nodes(104, RADIUS)
    j = spherical_jn(ell, np.outer(p, r))
    return 16 * pi**2 * (j * (r * dr)) @ j.T


@cache
def wronskians(ell, k):
    """Express regular and irregular free waves in the exterior Coulomb basis."""
    rho = k * RADIUS
    eta = ALPHA * (MP**2 + 2 * k**2) / (2 * k * np.hypot(MP, k))
    f = rho * spherical_jn(ell, rho)
    g = -rho * spherical_yn(ell, rho)
    df = (ell + 1) / rho * f - rho * spherical_jn(ell + 1, rho)
    dg = (ell + 1) / rho * g + rho * spherical_yn(ell + 1, rho)

    def wave(fun):
        val = float(fun(ell, eta, rho))
        deriv = ((ell + 1) / rho + eta / (ell + 1)) * val
        deriv -= np.hypot(1, eta / (ell + 1)) * float(fun(ell + 1, eta, rho))
        return val, deriv

    F, dF = wave(mp.coulombf)
    G, dG = wave(mp.coulombg)
    return G * df - dG * f, G * dg - dG * g, dF * f - F * df, dF * g - F * dg


def match(base, X, H, angular, k):
    # t_out = (c + d t_in)(a + b t_in)^-1. Fold this boundary change
    # into the same three coefficients used for the neutral channels.
    a, b, c, d = map(np.diag, zip(*(wronskians(l, k) for l in angular)))
    right = np.linalg.inv(a + b @ base)
    return (c + d @ base) @ right, X @ right, H + X @ right @ b @ X.T


def nonrelativistic(V, B, e, weights):
    """Eq. (3.15) applied to V + B C Bᵀ. The quadratic term adds a second basis.

    With W = [B, Y], the new contact matrix in W is
    [[C + C N C, C], [C, 0]], where N = Bᵀ measure B / (4m).
    """
    quadratic = (V * weights) / (4 * MP)
    Y = (e[:, None] / (2 * MP) - 0.5) * B + quadratic @ B
    N = B.T @ (weights[:, None] * B) / (4 * MP)
    return (e[:, None] + e) * V / (2 * MP) + quadratic @ V, np.column_stack((B, Y)), N


def systems(n=80, *, table2=None, ekm_order=None, upper=MAX_P, radius_fm=0.9):
    """For each wave, keep the large fixed kernel separate from the contact basis."""
    q, w = nodes(n, upper)
    # The published comparison needs only the neutron–proton singlet S wave.
    cutoff, spectral = table2 if table2 else (CUTOFF, SPECTRAL)
    channels = [("np", 1)] if table2 else [("np", 1), ("nn", 1), ("np", -3), ("pp", 1)]
    for pair, tau in channels:
        mass, momenta = kinematics(pair)
        if pair == "np" and tau == 1:
            momenta = np.r_[momenta, 0.0]  # Table 8 scattering length
        p = np.r_[q, momenta]
        # The factor 100 on each leg converts the tabulated contact units.
        if ekm_order is None:
            regulator = 100 * np.exp(-((p / cutoff) ** 6))
            waves = partial_waves(
                p, pair, mass, tau, cutoff, spectral, historical=table2 is not None
            )
        else:
            regulator = 100 * np.exp(-((p * radius_fm / (2 * HBARC)) ** 2))
            waves = semilocal.partial_waves(p, pair, mass, tau, ekm_order, radius_fm)
        pp = pair == "pp"
        nonrel = pp or ekm_order is not None
        for wave, potential in waves.items():
            powers = BASIS[wave]
            count = len(powers)
            basis = block_diag(*(regulator[:, None] * p[:, None] ** ls for ls in powers))
            angular = [ls[0] if ls else 4 for ls in powers]
            N = None
            if pp and ekm_order is None:
                # EKM already includes recoil in its nonrelativistic potential.
                energies = np.tile(np.hypot(p, mass), count)
                measure = np.tile(np.r_[w * q**2 / (2 * pi) ** 3, np.zeros(len(momenta))], count)
                potential, basis, N = nonrelativistic(potential, basis, energies, measure)
            if pp:
                coulomb = block_diag(*(coulomb_matrix(p, l) for l in angular))

            for index, k in enumerate(momenta):
                rows = np.concatenate([np.r_[:n, n + index] + i * len(p) for i in range(count)])
                on = np.arange(n, len(rows), n + 1)
                V = potential[np.ix_(rows, rows)]
                if pp:
                    alpha = ALPHA * (mass**2 + 2 * k**2) / (mass * np.hypot(mass, k))
                    V += alpha * coulomb[np.ix_(rows, rows)]
                g = np.tile(propagator(q, w, k, mass, nonrel, upper), count)
                scale = (k if k else HBARC) * (mass if nonrel else np.hypot(mass, k)) / (16 * pi**2)
                yield pair + "_" + wave, k, V, basis[rows], N, g, on, scale, angular


def reduce_system(k, V, B, g, on, scale, angular, pp):
    """Eliminate all off-shell momenta once. See the derivation in the model."""
    solved = np.linalg.solve(np.eye(len(g)) - V * g, np.column_stack((V[:, on], B)))
    K0, U = np.hsplit(solved, [len(on)])
    base = -scale * K0[on]
    X = sqrt(scale) * U[on].T
    H = B.T @ (g[:, None] * U)
    if pp:
        return match(base, X, H, angular, k)
    return base, X, H


# Eq. (2.5) in the basis above. Each positive integer selects one contact
# strength, in the order shown in the FlatPPL model. Zero means no term.
CONTACT = {
    "s0": [[1, 2, 4], [2, 3, 0], [4, 0, 0]],
    "s1": [[1, 2, 4, 5, 7], [2, 3, 0, 6, 0], [4, 0, 0, 0, 0], [5, 6, 0, 8, 0], [7, 0, 0, 0, 0]],
    "p0": [[1, 2], [2, 0]],
    "p1": [[1, 2], [2, 0]],
    "p2": [[1, 2, 3], [2, 0, 0], [3, 0, 0]],
    "d2": [[1]],
    "d3": [[1]],
}


def determinant(labels, matrices):
    """Expand det(I − C A) for a stack of A matrices by minors.

    A term with entries C[i,j] contributes the product of those entries
    times the corresponding minor of −A with rows j and columns i.
    """
    terms = {(): np.ones(len(matrices))}
    entries = list(zip(*np.nonzero(labels)))
    for order in range(1, len(labels) + 1):
        for selected in combinations(entries, order):
            i, j = zip(*selected)
            if len(set(i)) < order or len(set(j)) < order:
                continue
            key = tuple(sorted(labels[i, j]))
            minor = np.linalg.det(-matrices[:, i, :][:, :, j])
            terms[key] = terms.get(key, 0) + minor
    return terms


def response(name, rows):
    """Return exact numerator and denominator polynomials for the K matrix."""
    base, X, H, norms = zip(*rows)
    base, X, H = map(np.stack, (base, X, H))
    labels = np.array(CONTACT[name[3:]])
    Z = X
    if norms[0] is not None:
        # Write the quadratic contact of Eq. (3.15) as
        # (I − D blockdiag(0,N))^-1 D, D = [[C,C],[C,0]].
        # Move the fixed blocks to H and X. Only two linear copies of C remain.
        eye = np.eye(len(labels))
        zero = np.zeros_like(eye)
        mix = np.block([[eye, eye], [eye, zero]])
        H = mix @ (H + block_diag(zero, norms[0]))
        Z = mix @ X
        labels = block_diag(labels, labels)

    # Matrix determinant lemma for t_ij = base_ij − x_iᵀ (I − C H)^-1 C z_j.
    pairs = [(0, 0)] if base.shape[1] == 1 else [(0, 0), (0, 1), (1, 1)]
    blocks = [H] + [H + Z[:, :, j, None] * X[:, None, :, i] for i, j in pairs]
    terms = determinant(labels, np.concatenate(blocks))
    keys = sorted(terms, key=lambda x: (len(x), x))
    coefs = np.stack([terms[key] for key in keys], axis=1)
    den, *shifted = np.split(coefs, len(blocks))
    numerators = [(base[:, i, j, None] - 1) * den + m for (i, j), m in zip(pairs, shifted)]
    degree = max(map(len, keys))
    # In FlatPPL the first entry is 1, so index 1 pads every short product.
    index = np.array([[i + 1 for i in key] + [1] * (degree - len(key)) for key in keys])
    return {"terms": index.T, "weights": np.vstack([den, *numerators])}


def coefficients(n=80, *, table2=None, ekm_order=None, upper=MAX_P, radius_fm=0.9):
    blocks = {}
    grid = systems(n, table2=table2, ekm_order=ekm_order, upper=upper, radius_fm=radius_fm)
    for name, k, V, B, N, g, on, scale, angular in grid:
        block = reduce_system(k, V, B, g, on, scale, angular, name.startswith("pp"))
        blocks.setdefault(name, []).append((*block, N))
    return {name: response(name, rows) for name, rows in blocks.items()}


# Pilot coordinates only. These are Tables 2–4 at (450,700) MeV.
# Table 3 gives one D for ε1. Use it as the first starting value and
# start the second at zero. Both are free in the posterior.
START = {
    "singlet": [-0.1289, -0.1247, -0.1272, 2.1217, -24.7288, 0.8214],
    "np_s1": [-0.1599, 0.6275, -23.8555, 4.3807, -0.5045, 2.0296, 0.0, -1.2250],
    "pp_p2": [-0.6217, 4.0340, 0.2274],
    "pp_p0": [1.1913, 1.2190],
    "pp_p1": [-0.7576, 4.2099],
    "np_p1": [0.2072, 2.3968],
    "pp_d2": [-2.3398],
    "np_d2": [-1.3578],
    "np_d3": [-1.7522],
}


def phases(block, group, parameters):
    """Use the same Stapp phase convention as in phase-shifts.flatppl."""
    products = np.r_[1, parameters][block["terms"] - 1].prod(axis=0)
    values = block["weights"] @ products
    if group == "nn_s0":
        return [-values[1:] / values[:1]]
    if group == "np_s0":
        return [np.degrees(np.arctan(values[10:19] / values[:9]))]
    if len(values) == 18:
        return [np.degrees(np.arctan(values[9:] / values[:9]))]
    den, x, y, z = np.split(values, 4)
    a, h, b = x / den, y / den, z / den
    det = a * b - h * h
    total = np.arctan2(a + b, 1 - det)
    difference = np.arctan2(a - b, 1 + det)
    first = (total + difference) / 2
    mix = np.arctan2(-2 * h, np.hypot(1 + det, a - b)) / 2
    if group == "np_s1":
        mix = np.where(first < 0, -mix, mix)
        first = first % pi
    return np.degrees([first, mix, (total - difference) / 2])


def bend(residual, center, axes, n, *, quartic=False):
    """Approximate the conditional mode along n weak S-wave directions.

    Each block has at most two such directions. Fit a small polynomial
    to the mode near the origin. This shift affects only coordinates.
    """
    modes, terms = [], []

    def objective(strong, weak):
        return residual(center + axes @ np.r_[strong, weak])

    # Use the same monomial order as shift_terms in the respective models.
    radius = 3 if quartic else 2
    for weak in product(range(-radius, radius + 1), repeat=n):
        if quartic and not any(weak):
            continue
        x, y = (weak[0], 0) if n == 1 else weak
        row = [x * x, x**3] if n == 1 else [x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3]
        if quartic:
            row.extend([x**4] if n == 1 else [x**4, x**3 * y, x * x * y * y, x * y**3, y**4])
        weight = np.exp(-(x * x + y * y) / 9) if quartic else 1.0
        mode = least_squares(objective, np.zeros(len(axes) - n), args=(weak,)).x
        modes.append(weight * mode)
        terms.append(weight * np.asarray(row))
    return np.linalg.lstsq(terms, modes, rcond=None)[0].T


def fit_groups(blocks, start):
    """Fit the independent groups of waves to set the sampling coordinates."""
    # Eq. (6.1), in the units of Tables 2–4. Use one natural unit
    # except for the two enhanced S-wave D¹ coefficients (§6.1.1).
    a = 4 * pi / F**2 / 1e4
    b, d = a / 0.5**2, a / 0.5**4
    scales = [
        [a, a, a, b, 10 * d, d],
        [a, b, 10 * d, d, b, d, d, d],
        [b, d, d],
        [b, d],
        [b, d],
        [b, d],
        [d],
        [d],
        [d],
    ]
    # At Q⁵ EKM fits a separate derivative contact for the pp singlet.
    split = len(start["singlet"]) == 7
    if split:
        scales[0].append(b)
    # EGM Eq. (5.8), from Bergervoet et al., Table V, 25 MeV interpolated.
    # https://nn-online.org/eprints/pdf/87.02.pdf
    target = dict(PWA, nn_s0=np.array([-18.9]))
    target["pp_s0"] = PWA["pp_s0"] + [0.1053, 0.0344, 0.0135, 0.001, 0, 0, 0, 0, 0]
    # Match the errors in nijmegen.flatppl.
    uncertainty = {}
    for key, errors in PWA.items():
        if key.endswith("_sd"):
            wave = key[:-3]
            extra = (
                0 if wave in ("np_s0", "pp_s0", "np_s1", "np_e1") else 0.03 * max(abs(PWA[wave]))
            )
            uncertainty[wave] = np.hypot(errors, extra)
    uncertainty["nn_s0"] = np.array([0.4])  # EGM Eq. (6.6)

    def residual(z, group, width):
        c = z * width
        if group == "singlet":
            names = ["np_s0", "pp_s0", "nn_s0"]
            pred = []
            for i, name in enumerate(names):
                slope = c[6] if split and name == "pp_s0" else c[3]
                pred.append(phases(blocks[name], name, [c[i], slope, c[4], c[5]])[0])
        else:
            names = {"np_s1": ["np_s1", "np_e1", "np_d1"], "pp_p2": ["pp_p2", "pp_e2"]}.get(
                group, [group]
            )
            pred = phases(blocks[group], group, c)
        return np.concatenate([z] + [(p - target[n]) / uncertainty[n] for p, n in zip(pred, names)])

    for (group, initial), prior in zip(start.items(), scales, strict=True):
        width = np.array(prior)
        cost = partial(residual, group=group, width=width)
        pilot = least_squares(cost, initial / width, max_nfev=2000)
        yield group, width, pilot, cost


def sampling_chart(blocks):
    """Rotate and scale the independent normal priors without changing them."""
    shifts, widths, axes, curves = [], [], [], []
    for group, width, pilot, residual in fit_groups(blocks, START):
        _, s, rotation = np.linalg.svd(pilot.jac, full_matrices=False)
        shifts.extend(-s * (rotation @ pilot.x))
        widths.extend(s)
        axes.append(width[:, None] * rotation.T / s)
        if group in ("singlet", "np_s1"):
            curves.append(bend(residual, pilot.x, rotation.T / s, 1 if group == "singlet" else 2))

    # Keep one singlet and two triplet directions in z along with the
    # P and D waves. The conditional Normal in the model shifts the rest.
    linear = np.r_[5, 12:26]
    curved = np.r_[0:5, 6:12]
    return {
        "mean": np.array(shifts)[linear],
        "sd": np.array(widths)[linear],
        "offset": np.array(shifts)[curved],
        "scale": np.array(widths)[curved],
        "axes": block_diag(*axes)[:, np.r_[linear, curved]],
        "bend": block_diag(*curves),
    }


if __name__ == "__main__":
    data = coefficients()
    data["chart"] = sampling_chart(data)
    # Eq. (5.1) in GeV, in the column order of Table 2. Each block uses the
    # same singlet monomials as the refit, with its own interaction and cutoffs.
    data["table2"] = [
        coefficients(table2=pair)["np_s0"]["weights"]
        for pair in [(0.45, 0.50), (0.60, 0.60), (0.45, 0.70), (0.60, 0.70)]
    ]
    (HERE / "response.json").write_text(json.dumps(data, default=lambda a: a.tolist()) + "\n")
