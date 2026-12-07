"""Prepare the 6 keV spectra and calibrations from RODARE record 3706.

Run with NumPy and SciPy. Pass the original release ZIP.
"""

import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import expit, log_ndtr, ndtr, xlogy


RAW_BIN_NS = 0.003
BIN_NS = 8 * RAW_BIN_NS
EDGES = -0.480 + BIN_NS * np.arange(170)


def read_spectrum(archive, sample):
    filename, = (
        name for name in archive.namelist()
        if f"/PALS/PALS/{sample}/" in name and "_6.00keV_" in name
    )
    header, *body = archive.read(filename).decode().splitlines()
    assert float(header.split("_")[-1][:-2]) == RAW_BIN_NS
    raw = np.array([int(line) for line in body if line.strip()])
    peak = int(raw.argmax())
    raw_edges = peak + np.rint(EDGES / RAW_BIN_NS).astype(int)
    counts = raw[raw_edges[0]:raw_edges[-1]].reshape(-1, 8).sum(axis=1)
    baseline = float(raw[peak - 4000:peak - 200].mean())

    # The long-delay sideband is disjoint from the lifetime fit window.
    indices = peak + np.arange(round(3.6 / RAW_BIN_NS), round(8.0 / RAW_BIN_NS))
    times = (indices - peak + 0.5) * RAW_BIN_NS
    sideband = raw[indices]

    def tail_residual(log_params):
        log_amplitude, log_lifetime = log_params
        expected = baseline + np.exp(log_amplitude - times / np.exp(log_lifetime))
        return 2 * (np.sqrt(expected) - np.sqrt(sideband))

    # Use the Poisson score for the sideband calibration.
    def tail_score(log_params):
        log_amplitude, log_lifetime = log_params
        expected = baseline + np.exp(log_amplitude - times / np.exp(log_lifetime))
        return np.sum(expected - xlogy(sideband, expected))

    initial = least_squares(tail_residual, [np.log(100.0), np.log(3.0)]).x
    fit = minimize(tail_score, initial, method="Nelder-Mead", options={"xatol": 1e-10})
    amplitude, lifetime = np.exp(fit.x)
    return {
        "counts": counts.tolist(),
        "baseline_per_bin": baseline * 8,
        "tail_lifetime_ns": float(lifetime),
        "tail_fraction": float(amplitude * lifetime / (RAW_BIN_NS * raw.sum())),
    }


def exgaussian_cdf(lifetime, center, width):
    z = (EDGES - center) / width
    w = width / lifetime
    return ndtr(z) - np.exp(-w * z + 0.5 * w * w + log_ndtr(z - w))


def expected(spectrum, resolution, lifetime_params):
    core_width, wide_width, offset, core_fraction = resolution
    short, gap, short_fraction, time_zero = lifetime_params

    def cdf(lifetime):
        return (
            core_fraction * exgaussian_cdf(lifetime, time_zero, core_width)
            + (1 - core_fraction) * exgaussian_cdf(lifetime, time_zero + offset, wide_width)
        )

    main = short_fraction * cdf(short) + (1 - short_fraction) * cdf(short + gap)
    tail_fraction = spectrum["tail_fraction"]
    total = sum(spectrum["counts"])
    mass = np.diff((1 - tail_fraction) * main + tail_fraction * cdf(spectrum["tail_lifetime_ns"]))
    mass = np.maximum(mass, 1e-15) + spectrum["baseline_per_bin"] / total
    return (total / mass.sum()) * mass


def physical(params):
    return [0.20 * np.exp(0.30 * params[0]), 0.23 * np.exp(0.60 * params[1]),
            expit(1.4 + params[2]), -0.140 + 0.040 * params[3]]


def calibrate(reference):
    # Fig. 4 values at 6 keV for the unirradiated reference.
    fixed_lifetimes = [0.1908, 0.3870 - 0.1908, 0.754]
    counts = np.asarray(reference["counts"])

    def residual(params):
        predicted = expected(reference, params[:4], [*fixed_lifetimes, params[4]])
        return 2 * (np.sqrt(predicted) - np.sqrt(counts))

    fit = least_squares(residual, [0.096, 0.13, 0.077, 0.57, -0.126],
                        bounds=([0.035, 0.07, 0.0, 0.1, -0.30], [0.13, 0.22, 0.15, 0.98, 0.05]))
    return fit.x[:4]


def condition_coordinates(spectrum, resolution):
    counts = np.asarray(spectrum["counts"])

    def residual(params):
        return 2 * (np.sqrt(expected(spectrum, resolution, physical(params))) - np.sqrt(counts))

    fit = least_squares(residual, np.zeros(4))
    information = fit.jac.T @ fit.jac + np.eye(4)
    factor = np.linalg.cholesky(np.linalg.inv(information))
    spectrum["center"] = fit.x.tolist()
    spectrum["factor"] = factor.tolist()
    short, gap, fraction, _ = physical(fit.x)
    print(f"Lifetime check {short * 1000:.2f} ps, {(short + gap) * 1000:.2f} ps, short fraction {fraction:.4f}")


def export(path):
    with ZipFile(path) as archive:
        reference, before, after = (read_spectrum(archive, sample) for sample in ("Reference", "3.5e15", "3.5e16"))
    response = calibrate(reference)
    for spectrum in (before, after):
        condition_coordinates(spectrum, response)
    return {
        "before": before,
        "after": after,
        "lower_indices": list(range(1, len(EDGES))),
        "upper_indices": list(range(2, len(EDGES) + 1)),
        "resolution": dict(zip(("core_width", "wide_width", "offset", "fraction"), response.tolist(), strict=True)),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python prepare-data.py RELEASE.zip")
    data = export(sys.argv[1])
    Path(__file__).with_name("data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
