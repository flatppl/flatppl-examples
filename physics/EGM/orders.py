"""Run python orders.py to rebuild the EKM fits with NumPy, SciPy and mpmath."""

import json

import numpy as np
from scipy.optimize import least_squares
from scipy.special import softmax

import cross_section as cross
import deuteron
import prepare as nn
import prepare_ekm as ekm
from semilocal import M


def lower_contacts(blocks, order):
    """EKM §IV. Fit LO through 25 MeV and Q², Q³ through 100 MeV.

    LO has just the constant S-wave terms. At Q² and Q³ each S wave
    gains a slope, each P wave one contact and ³S₁–³D₁ one mixing term.
    """
    target, err = ekm.observations()
    size = 4 if order == 0 else 6
    params = {name: np.zeros(np.max(nn.CONTACT[name[3:]])) for name in blocks}

    def fit(group, keys, indices):
        block = blocks[group]
        c = params[group]
        if group in ("np_s1", "pp_s0"):
            anchor = ekm.anchor(block, 9, 0, np.tan(np.radians(target[group][0])))
            c[0] = ekm.ratio(anchor, ekm.products(block, c[1:]))

        def residual(x):
            values = c.copy()
            values[indices] = x
            phases = nn.phases(block, group, values)
            return np.concatenate(
                [(y[:size] - target[k][:size]) / err[k][:size] for k, y in zip(keys, phases)]
            )

        result = least_squares(residual, c[indices], max_nfev=2000)
        if not result.success:
            raise RuntimeError(f"{group} order {order}: {result.message}")
        c[indices] = result.x

    fit("pp_s0", ["pp_s0"], [0] if order == 0 else [0, 1])
    if order == 0:
        fit("np_s1", ["np_s1"], [0])
    else:
        fit("np_s1", ["np_s1", "np_e1"], [0, 1, 4])
        for group in ("pp_p0", "pp_p1", "pp_p2", "np_p1"):
            fit(group, [group], [0])
    for key, n, length in (("np_s0", 10, ekm.A_NP), ("nn_s0", 1, ekm.A_NN)):
        c = params[key]
        c[1] = params["pp_s0"][1]
        rows = ekm.anchor(blocks[key], n, n - 1, -length)
        c[0] = ekm.ratio(rows, ekm.products(blocks[key], c[1:]))
    return params


def modes(blocks, order, radius_fm, start=ekm.START):
    """Use conditional pilot fits to initialize the joint S-wave mode."""
    groups = list(ekm.fit_groups(blocks, order, start, radius_fm))
    _, sw, sing, sr = groups[0]
    _, tw, trip, tr = groups[1]
    anchor = ekm.anchor(blocks["np_s0"], 10, 9, -ekm.A_NP)

    def contacts(z):
        singlet = sw * z[: len(sw)]
        const = ekm.ratio(anchor, ekm.products(blocks["np_s0"], singlet[1:4]))
        triplet, _ = ekm.triplet(blocks, tw * z[len(sw) :])
        return singlet, const, triplet

    def residual(z):
        _, const, triplet = contacts(z)
        return np.r_[sr(z[: len(sw)]), tr(z[len(sw) :])[:-1], 4 * (triplet[0] - const) / const]

    joint = least_squares(residual, np.r_[sing.x, trip.x], max_nfev=2000)
    if not joint.success:
        raise RuntimeError(joint.message)
    s, c, t = contacts(joint.x)
    params = {key: width * fit.x for key, width, fit, _ in groups[2:]}
    nn_rows = ekm.anchor(blocks["nn_s0"], 1, 0, -ekm.A_NN)
    nn_const = ekm.ratio(nn_rows, ekm.products(blocks["nn_s0"], s[1:4]))
    params.update(
        np_s0=np.r_[c, s[1:4]],
        nn_s0=np.r_[nn_const, s[1:4]],
        pp_s0=np.r_[s[0], s[-1] if order == 5 else s[1], s[2:4]],
        np_s1=t,
    )
    return params


def calculate(order, radius_fm, start=ekm.START, energies=cross.ENERGIES_MEV):
    blocks = ekm.coefficients(order=order, radius_fm=radius_fm)
    if order >= 4:
        blocks["pole"] = deuteron.pole(order, radius_fm, blocks["np_s1"]["terms"])
        params = modes(blocks, order, radius_fm, start)
    else:
        params = lower_contacts(blocks, order)
    response = cross.response(order, radius_fm, energies=energies)
    return blocks, params, response, cross.total(blocks, response, params)


def remainder(curves, radius_fm, energies=cross.ENERGIES_MEV, nodes=64):
    """Covariance in mb² of all orders above k, following Meléndez et al.

    https://arxiv.org/abs/1904.10581, §§II and V. Fit the scale and length to
    the *calculated* increments at fixed contact estimates. No cross-section
    measurements enter. Omit Q¹, absent in this expansion.
    """
    _, p = nn.kinematics("np", energies / 1000)
    q = (p**8 + M**8) / (p**7 + M**7) / ekm.breakdown(radius_fm)
    orders = np.arange(2, len(curves) + 1)
    c = np.diff(curves, axis=0) / (curves[0] * q ** orders[:, None])

    # Independent zero-mean coefficient functions with a shared squared
    # exponential kernel. Integrate over a log-uniform length in [20, 500] MeV.
    x, w = np.polynomial.legendre.leggauss(nodes)
    length = 0.1 * 5**x
    corr = np.exp(-0.5 * ((p[:, None] - p) / length[:, None, None]) ** 2)
    chol = np.linalg.cholesky(corr)
    # Scaled inverse chi-squared prior on the variance, ν₀ = 3 and scale 1.
    # Integrate the variance analytically before averaging over the length.
    dof = 3 + c.size
    ss = 3 + np.sum(np.linalg.solve(chol, c.T) ** 2, axis=(1, 2))
    logdet = np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    weights = softmax(np.log(w) - len(c) * logdet - dof / 2 * np.log(ss))
    kernel = np.tensordot(weights * ss / (dof - 2), corr, axes=1)
    qq = np.outer(q, q)
    return np.outer(curves[0], curves[0]) * kernel * qq ** (orders[-1] + 1) / (1 - qq)


if __name__ == "__main__":
    radius = 0.9
    curves = []
    for k in (0, 2, 3, 4, 5):
        data, _, response, totals = calculate(k, radius)
        curves.append(totals)
        if k >= 4:
            data["chart"] = ekm.ekm_chart(data, k, radius_fm=radius)
            data["total"] = response
            data["omitted"] = remainder(curves, radius)
            (nn.HERE / f"ekm-q{k}.json").write_text(
                json.dumps(data, default=lambda a: a.tolist()) + "\n"
            )
