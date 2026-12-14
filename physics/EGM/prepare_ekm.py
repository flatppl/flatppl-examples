"""Build the EKM responses with NumPy, SciPy and mpmath.

The two models use the same laboratory energies, partial waves and contact priors
as the original EGM example. The interactions and coefficients differ.
"""

import json
from math import pi

import numpy as np
from scipy.linalg import block_diag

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


def coefficients(n=130, upper=3.0, *, order=4):
    """Solve Eq. (A.1) with the regulator of EKM §III and nonrelativistic propagators."""
    return nn.coefficients(n, ekm_order=order, upper=upper)


def anchor(block, contacts, offset, index):
    """Hold the pilot reaction matrix fixed at one low energy.

    Each polynomial is affine in the constant contact C0. Thus fixing
    a ratio gives A + C0 B = 0, with A and B independent of C0.
    """
    terms = block["terms"] - 1
    w = block["weights"]
    prod = np.r_[1, contacts][terms].prod(axis=0)
    den, num = w[index], w[index + offset]
    diff = num - (num @ prod) / (den @ prod) * den
    linear = np.any(terms == 1, axis=0)
    return np.stack((np.where(linear, 0, -diff), np.where(linear, diff, 0)))


def projected(blocks, group, width, pilot, residual):
    """Remove the leading singlet or triplet constants from the rotation.

    Use 5 MeV (np), 1 MeV (pp), threshold (nn) and 1 MeV (triplet).
    A separate Normal draw varies each constant around its anchor.
    """
    c = width * pilot.x
    if group == "singlet":
        info = [("np_s0", 10, 1), ("pp_s0", 9, 0), ("nn_s0", 1, 0)]
        slopes = [0, 3 if len(c) == 7 else 0, 0]

        def params(i, x):
            return np.array([x[slopes[i]], x[1], x[2]])
    else:
        info = [("np_s1", 9, 0)]

        def params(i, x):
            return x

    m = len(info)
    center = pilot.x[m:]
    mats = []
    for i, (name, offset, j) in enumerate(info):
        vals = np.r_[c[i], params(i, c[m:])]
        mats.append(anchor(blocks[name], vals, offset, j))

    def conditional(z):
        vals = []
        for i, (name, _, _) in enumerate(info):
            terms = blocks[name]["terms"] - 1
            v = np.r_[1, 1, params(i, width[m:] * z)]
            a, b = mats[i] @ v[terms].prod(axis=0)
            vals.append(a / b / width[i])
        return np.array(vals)

    def cost(z):
        return residual(np.r_[conditional(z), z])

    # Differentiate only the small change of coordinates at the pilot.
    step = 1e-6 * np.eye(len(center))
    grad = np.stack(
        [(conditional(center + h) - conditional(center - h)) / 2e-6 for h in step], axis=1
    )
    jac = pilot.jac[:, m:] + pilot.jac[:, :m] @ grad
    sizes = np.linalg.norm(pilot.jac[:, :m], axis=0)
    return cost, center, jac, width[m:], sizes, mats


def ekm_chart(blocks, start):
    """Use the inverse singular values for widths along the pilot axes."""
    shifts, widths, axes, curves = [], [], [], []
    anchor_scale, anchors = [], []
    for group, width, pilot, residual in nn.fit_groups(blocks, start):
        center, jac = pilot.x, pilot.jac
        if group in ("singlet", "np_s1"):
            residual, center, jac, width, scale, mats = projected(
                blocks, group, width, pilot, residual
            )
            anchor_scale.extend(scale)
            anchors.extend(mats)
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
    # u contains the remaining S-wave directions. v supplies the four constants.
    ns = len(start["singlet"]) - 3
    linear = np.r_[ns - 1, ns + 5 : ns + 19]
    curved = np.r_[: ns - 1, ns : ns + 5]
    matrix = block_diag(*axes)[:, np.r_[linear, curved]]
    # Keep indices 1–26 in the order of the 2005 model. Put C_pp last.
    if ns == 4:
        matrix = matrix[np.r_[:3, 4:23, 3]]
    return {
        "mean": np.array(shifts)[linear],
        "sd": np.array(widths)[linear],
        "offset": np.array(shifts)[curved],
        "scale": np.array(widths)[curved],
        "axes_z": matrix[:, :15],
        "axes_u": matrix[:, 15:],
        "bend": block_diag(*curves),
        "singlets": anchors[:3],
        "triplet": anchors[3],
        "strength": anchor_scale,
        "unit": 4 * pi / nn.F**2 / 1e4,
    }


def prepare(order):
    data = coefficients(order=order)
    # The fifth-order paper separates C_pp and C_np. Start both at C_np.
    start = START.copy()
    if order == 5:
        start["singlet"] = [*START["singlet"], START["singlet"][3]]
    data["chart"] = ekm_chart(data, start)
    return data


if __name__ == "__main__":
    for order in (4, 5):
        data = prepare(order)
        (nn.HERE / f"ekm-q{order}.json").write_text(
            json.dumps(data, default=lambda a: a.tolist()) + "\n"
        )
