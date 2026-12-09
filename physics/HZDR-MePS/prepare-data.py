"""Prepare the 6 keV spectra, sidebands and NUTS coordinates from RODARE record 3706.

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


def response_parameters(z):
    core = 0.085 * np.exp(0.35 * z[0])
    return core, core + 0.045 * np.exp(0.65 * z[1]), 0.075 + 0.07 * z[2], expit(z[3])


def lifetime_parameters(z):
    return 0.20 * np.exp(0.5 * z[0]), 0.20 * np.exp(0.9 * z[1]), expit(1.0 + z[2]), -0.14 + 0.08 * z[3]


def sampling_chart(spectra):
    # Precondition NUTS without changing the prior on the physical parameters.
    # This pilot uses the numerical data only. It sets no lifetime or response.
    def residual(z):
        response = response_parameters(z[:4])
        scores = [z]
        for index, spectrum in enumerate(spectra):
            start = 4 + 4 * index
            predicted = expected(spectrum, response, lifetime_parameters(z[start:start + 4]))
            scores.append(2 * (np.sqrt(predicted) - np.sqrt(spectrum["counts"])))
        return np.concatenate(scores)

    fit = least_squares(residual, np.zeros(16))
    information = fit.jac.T @ fit.jac
    factor = np.linalg.cholesky(np.linalg.inv(information))
    inverse_factor = np.linalg.solve(factor, np.eye(16))
    return {
        "center": fit.x.tolist(),
        "factor": factor.tolist(),
        "prior_mean": (-inverse_factor @ fit.x).tolist(),
        "prior_cov": (inverse_factor @ inverse_factor.T).tolist(),
    }


def export(path):
    with ZipFile(path) as archive:
        spectra = [read_spectrum(archive, sample) for sample in ("Reference", "3.5e15", "3.5e16")]
    return {
        **dict(zip(("reference", "before", "after"), spectra, strict=True)),
        "chart": sampling_chart(spectra),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python prepare-data.py RELEASE.zip")
    data = export(sys.argv[1])
    Path(__file__).with_name("data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
