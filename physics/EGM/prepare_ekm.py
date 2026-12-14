"""Build the EKM scattering and bound-state responses with NumPy, SciPy and mpmath."""

from math import pi

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import least_squares

import prepare as nn

# EKM, arXiv:1412.0142, Table II, R = 0.9 fm. Order as in prepare.CONTACT.
START = {
    "singlet": [0.1600, 0.1648, 0.1631, -0.0400, -1.8080, 3.0136],
    "np_s1": [0.1688, -0.3844, -8.0894, 6.4034, 0.4092, -0.3181, -0.3157, 1.2225],
    "pp_p2": [0.3189, -0.4398, -0.2343],
    "pp_p0": [0.7812, 0.6311],
    "pp_p1": [1.1253, 0.3656],
    "np_p1": [0.8095, 1.6652],
    "pp_d2": [0.9617],
    "np_d2": [0.0259],
    "np_d3": [-0.4103],
}


# EKM, §VII, and EGM Table 8 for np, Eq. (6.6) for nn, in fm.
A_NP, A_NN = -23.739, -18.9
UNIT = 4 * pi / nn.F**2 / 1e4


def observations():
    """EKM Eq. (4.32), using NN-OnLine for the four analyses in one convention."""
    rows = np.genfromtxt(nn.HERE / "ekm-phases.wsv", names=True, dtype=None, encoding="utf-8")
    target, errors = {}, {}
    for key in dict.fromkeys(rows["wave"]):
        wave = rows[rows["wave"] == key]
        ref = wave["pwa93"]
        # PWA93 Tables IV–V suppress errors below 0.0005°. Use their upper bound.
        stat = np.where(wave["stat"] > 0, wave["stat"], 0.0005)
        errors[key] = np.maximum.reduce(
            [stat] + [abs(wave[alt] - ref) for alt in ("nijm1", "nijm2", "reid93")]
        )
        target[key] = ref.copy()
    # Modified Coulomb phases. Bergervoet et al., Table V, 25 MeV interpolated.
    target["pp_s0"][:4] += [0.1053, 0.0344, 0.0135, 0.001]
    return target, errors


def coefficients(n=130, upper=3.0, *, order=4, radius_fm=0.9):
    return nn.coefficients(n, ekm_order=order, upper=upper, radius_fm=radius_fm)


def anchor(block, offset, index, value):
    """Solve numerator / denominator = value for the constant contact."""
    weights = block["weights"]
    diff = weights[index + offset] - value * weights[index]
    linear = np.any(block["terms"] == 2, axis=0)
    return np.stack((np.where(linear, 0, -diff), np.where(linear, diff, 0)))


def ratio(rows, products):
    a, b = rows @ products
    return a / b


def products(block, higher):
    return np.r_[1, 1, higher][block["terms"] - 1].prod(axis=0)


def triplet(blocks, higher):
    """The pole fixes C̃₃S₁ for each set of seven remaining triplet contacts."""
    pole = blocks["pole"]
    terms = products(blocks["np_s1"], higher)
    mode = pole["modes"] @ terms
    pd = 100 * (mode @ pole["d_weight"] @ mode) / (mode @ pole["norm"] @ mode)
    return np.r_[ratio(pole["coupling"], terms), higher], pd


def breakdown(radius_fm):
    """EKM §VII, in GeV."""
    return 0.6 if radius_fm <= 1.0 else (0.5 if radius_fm == 1.1 else 0.4)


def fit_groups(blocks, order, start=START, radius_fm=0.9):
    """Pilot only. The FlatPPL model evaluates both spin constraints jointly."""
    target, errors = observations()
    a = UNIT
    # Use the breakdown scale from §VII in the naturalness estimate (4.31).
    cutoff = breakdown(radius_fm)
    b, d = a / cutoff**2, a / cutoff**4
    pp = blocks["pp_s0"]
    np0 = blocks["np_s0"]
    np_anchor = anchor(np0, 10, 9, -A_NP)

    def misfit(key, pred):
        return (pred[:8] - target[key]) / errors[key]

    def singlet(c):
        slope = c[-1] if order == 5 else c[1]
        pred = nn.phases(pp, "pp_s0", [c[0], slope, c[2], c[3]])[0]
        if order == 4:
            return misfit("pp_s0", pred)
        const = ratio(np_anchor, products(np0, c[1:4]))
        np_pred = nn.phases(np0, "np_s0", np.r_[const, c[1:4]])[0]
        return np.r_[misfit("pp_s0", pred), misfit("np_s0", np_pred)]

    def fit(group, initial, width, residual):
        width = np.asarray(width)

        def cost(z):
            return np.r_[z, residual(z * width)]

        pilot = least_squares(cost, initial / width, max_nfev=2000)
        if not pilot.success:
            raise RuntimeError(f"{group} pilot: {pilot.message}")
        return group, width, pilot, cost

    initial = start["singlet"]
    split = order == 5
    group = fit(
        "singlet",
        [initial[1], *initial[3:]] + ([initial[3]] if split else []),
        [a, b, d, d] + ([b] if split else []),
        singlet,
    )
    yield group
    ref = ratio(np_anchor, products(np0, (group[1] * group[2].x)[1:4]))

    def coupled(higher):
        c, pd = triplet(blocks, higher)
        s, eps, dw = nn.phases(blocks["np_s1"], "np_s1", c)
        return np.r_[
            misfit("np_s1", s),
            misfit("np_e1", eps),
            misfit("np_d1", dw),
            pd - 5,
            4 * (c[0] - ref) / ref,
        ]

    yield fit("np_s1", start["np_s1"][1:], [b, d, d, b, d, d, d], coupled)
    for name in list(start)[2:]:

        def residual(c, name=name):
            pred = nn.phases(blocks[name], name, c)
            if name == "pp_p2":
                return np.r_[misfit(name, pred[0]), misfit("pp_e2", pred[1])]
            return misfit(name, pred[0])

        count = len(start[name])
        width = [d] if count == 1 else [b] + [d] * (count - 1)
        yield fit(name, start[name], width, residual)


def projected(block, width, pilot, residual):
    """Vary the pp constant around the value giving the pilot phase at 1 MeV."""
    center = pilot.x[1:]
    c = width * pilot.x
    slope = -1 if len(c) == 5 else 1
    ref = nn.phases(block, "pp_s0", [c[0], c[slope], c[2], c[3]])[0][0]
    matrix = anchor(block, 9, 0, np.tan(np.radians(ref)))

    def conditional(z):
        vals = np.r_[0, width[1:] * z]
        return ratio(matrix, products(block, [vals[slope], vals[2], vals[3]])) / UNIT

    def cost(z):
        return residual(np.r_[conditional(z), z])

    step = 1e-6 * np.eye(len(center))
    grad = np.array([(conditional(center + h) - conditional(center - h)) / 2e-6 for h in step])
    jac = pilot.jac[:, 1:] + pilot.jac[:, :1] * grad
    return cost, center, jac, width[1:], np.linalg.norm(pilot.jac[:, 0]), matrix


def ekm_chart(blocks, order, start=START, radius_fm=0.9):
    """Use the inverse singular values for widths along the pilot axes."""
    shifts, widths, axes, curves = [], [], [], []
    for group, width, pilot, residual in fit_groups(blocks, order, start, radius_fm):
        center, jac = pilot.x, pilot.jac
        if group == "singlet":
            residual, center, jac, width, scale, pp = projected(
                blocks["pp_s0"], width, pilot, residual
            )
        _, s, rotation = np.linalg.svd(jac, full_matrices=False)
        shifts.extend(-s * (rotation @ center))
        widths.extend(s)
        axes.append(width[:, None] * rotation.T / s)
        if group in ("singlet", "np_s1"):
            curves.append(
                nn.bend(
                    residual, center, rotation.T / s, 1 if group == "singlet" else 2, quartic=True
                )
            )

    # z contains the three weak S-wave directions and the P and D waves.
    ns = 4 if order == 5 else 3
    linear = np.r_[ns - 1, ns + 5 : ns + 19]
    curved = np.r_[: ns - 1, ns : ns + 5]
    matrix = block_diag(*axes)[:, np.r_[linear, curved]]
    if order == 5:
        matrix = matrix[np.r_[:3, 4:23, 3]]
    return {
        "mean": np.array(shifts)[linear],
        "sd": np.array(widths)[linear],
        "offset": np.array(shifts)[curved],
        "scale": np.array(widths)[curved],
        "axes_z": matrix[:, :15],
        "axes_u": matrix[:, 15:],
        "bend": block_diag(*curves),
        "np_length": anchor(blocks["np_s0"], 10, 9, -A_NP),
        "pp_center": pp,
        "nn_length": anchor(blocks["nn_s0"], 1, 0, -A_NN),
        "strength": scale,
        "unit": UNIT,
    }
