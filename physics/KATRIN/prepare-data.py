"""Prepare the wide-window count likelihood from Zenodo record 13644900.

Pass the count JSON, the systematic-input JSON and arXiv:2406.13516v1 PDF.
Requires NumPy, SciPy and pdftocairo. The FlatPPL model performs the inference.
"""

import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from numpy.polynomial.chebyshev import cheb2poly, chebvander
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.special import gammainc, xlogy


STEP = 0.025
LOSS_GRID = np.arange(0, 95, STEP)
ENERGY_GRID = np.arange(-4, 65, STEP)
MASS_GRID = np.linspace(-2, 3, 101)
ENDPOINT_CENTER = -0.2
ENDPOINT_SCALE = 1.3
MASS_CENTER = 0.5
MASS_SCALE = 0.9
DEGREE = 10

# Analyzing field, pinch field, voltage offset and column-density entries.
CALIBRATIONS = [
    ("knm1", "knm1", "knm1", 0),
    ("knm2", "knm2", "knm2", 1),
    ("knm3a4", "knm3a45", "knm3a", 2),
    ("knm3b", "knm3b", "knm3b", 3),
    ("knm3a4", "knm3a45", "knm4", 4),
    ("knm3a4", "knm3a45", "knm4", 4),
    ("knm5", "knm3a45", "knm5", 5),
]


def molecular_states(pdf):
    """Digitize the orange KNM5 curve in both top panels of Fig. 7."""
    with TemporaryDirectory() as work:
        svg = Path(work) / "figure.svg"
        subprocess.run(["pdftocairo", "-f", "26", "-l", "26", "-svg", pdf, str(svg)], check=True)
        figure = ElementTree.parse(svg)
    curves = [
        path.get("d") for path in figure.iter()
        if path.get("stroke", "").startswith("rgb(100%, 49.803162%") and len(path.get("d", "")) > 3000
    ]
    fsd = np.zeros(LOSS_GRID.size)
    axes = [(0, 4, 125.995277, 507.070340, 1.25), (18, 40, 526.126806, 907.201868, 0.125)]
    for curve, (lo, hi, left, right, ymax) in zip(curves, axes, strict=True):
        points = np.array([float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", curve)]).reshape(-1, 2)
        energy = lo + (hi - lo) * (points[:, 0] - left) / (right - left)
        density = ymax * (points[:, 1] - 238.069350) / (443.523232 - 238.069350)
        inside = (LOSS_GRID >= lo) & (LOSS_GRID < hi)
        fsd[inside] = STEP * np.maximum(np.interp(LOSS_GRID[inside], energy, density), 0)
    return fsd


def losses_with_scattering(fsd, inputs):
    """Convolve the molecular levels with up to three inelastic scatters."""
    threshold = 15.486
    parameters = np.asarray(inputs["EnergyLoss"]["Value"]).reshape(3, 3)

    def excitations(energy):
        return sum(amplitude * np.exp(-0.5 * ((energy - mean) / width)**2)
                   for amplitude, mean, width in parameters)

    loss = STEP * excitations(LOSS_GRID)
    continuum = LOSS_GRID >= threshold
    threshold_density = excitations(threshold)
    # Match the junction value and the probability remaining above threshold.
    exponent = 1 + threshold_density * threshold / (1 - loss[~continuum].sum())
    loss[continuum] = STEP * threshold_density * (threshold / LOSS_GRID[continuum])**exponent
    kernels = [fsd]
    for _ in range(3):
        kernels.append(fftconvolve(kernels[-1], loss)[:LOSS_GRID.size])
    return kernels


def field(inputs, name, prefix):
    item = inputs["ElectromagneticFields"][name]
    return np.array([v for key, v in zip(item["Elements"], item["Value"], strict=True)
                     if key == prefix or key.startswith(prefix + "-patch")])


def campaign_response(inputs, calibration, index, kernels):
    ana_key, max_key, offset_key, density_index = calibration
    ana = field(inputs, "MagneticFieldAna", ana_key)
    pinch = field(inputs, "MagneticFieldMax", max_key)
    offsets = field(inputs, "RetardingVoltageOffset", offset_key)
    broadening = field(inputs, "TransmissionBroadeningVariance", ana_key)
    source_field = inputs["ElectromagneticFields"]["MagneticFieldSource"]["Value"]
    source_var = inputs["SourcePotential"]["SourcePotentialBroadeningSquared"]["Value"][min(index, 3)]
    drift = inputs["PotentialDriftBroadeningSquared"]["Value"][index]
    column = inputs["GasDensity"]["Value"][density_index] * 3.64e-22
    angle, weight = leggauss(16)

    response = np.zeros(LOSS_GRID.size)
    for ba, bm, offset, variance in zip(ana, pinch, offsets, broadening, strict=True):
        cosine = 1 - (1 + angle) / 2 * (1 - np.sqrt(1 - source_field / bm))
        sine_squared = 1 - cosine**2
        energy = 18574 * (1 + 18574 / (2 * 510999)) * ba / source_field * sine_squared
        energy += offset - offsets.mean() + 0.04 * sine_squared
        coefficient = 0.007496 if index >= 2 else 0.000155
        efficiency = 1 - coefficient * np.arccos(cosine)**2
        maximum_scatter_mean = column / cosine
        patch = np.zeros_like(response)
        for scatter, loss in enumerate(kernels):
            probability = gammainc(scatter + 1, maximum_scatter_mean) / maximum_scatter_mean
            for shift, scale in zip(energy, probability * weight / 2 * efficiency, strict=True):
                patch += scale * np.interp(LOSS_GRID - shift, LOSS_GRID, loss, left=0, right=0)
        sigma = np.sqrt(max(variance + source_var + drift + 0.09**2, 1e-5))
        response += gaussian_filter1d(patch, sigma / STEP, mode="constant") / len(offsets)

    positive_energy = np.maximum(ENERGY_GRID, 0)
    curves = []
    for mass in MASS_GRID:
        integral = (np.maximum(positive_energy**2 - mass, 0)**1.5 - max(-mass, 0)**1.5) / 3
        integral *= 1 - 2e-5 * positive_energy
        curves.append(fftconvolve(integral, response)[:ENERGY_GRID.size])
    return offsets.mean(), CubicSpline(MASS_GRID, curves, axis=0)


def campaign_counts(rows, inputs, offset, index, response):
    selected = [r for r in rows if 18534 <= r["Retarding_voltage"] + offset and r["Retarding_voltage"] <= 18624]
    live_time = np.array([r["Live_time"] for r in selected])
    voltage = np.array([r["Retarding_voltage"] + offset - 18574 for r in selected])
    duration = np.array([
        np.dot(np.atleast_1d(r["Penning_duration"])**2, np.atleast_1d(r["Penning_total_duration"]))
        for r in selected
    ])
    penning = np.array([0, 3e-9, 1.5e-8, 3e-8, 1.2e-8, 0, 0])[index] * duration / (3 * live_time)
    slope = inputs["Background"]["BackgroundSlope"]["Value"][0 if index in (0, 1, 3) else 1]
    return {
        "voltage": voltage,
        "exposure_s": live_time,
        "observed": np.array([int(sum(r["Event_counts"])) for r in selected]),
        "efficiency": np.array([np.mean(r["Relative_efficiency"]) for r in selected]),
        "background_correction_cps": penning + slope * voltage,
        "response": response,
    }


def predict(point, mass, campaign):
    endpoint, signal, background = point
    spectrum = np.interp(endpoint - campaign["voltage"], ENERGY_GRID, campaign["response"](mass), left=0)
    rate = np.exp(signal) * spectrum * campaign["efficiency"]
    return campaign["exposure_s"] * (rate + np.exp(background) + campaign["background_correction_cps"])


def residuals(pars, mass, campaigns):
    values = []
    for pars_i, campaign in zip(pars.reshape(-1, 3), campaigns, strict=True):
        observed = campaign["observed"]
        expected = np.maximum(predict(pars_i, mass, campaign), 1e-12)
        deviance = np.maximum(expected - observed + xlogy(observed, observed / expected), 0)
        values.extend(np.sign(expected - observed) * np.sqrt(2 * deviance))
    return np.asarray(values)


def numerical_coordinates(campaigns):
    """Align the sampled coordinates with local Poisson curvature."""
    initial = np.tile([-0.10, -5.7, -1.7], len(campaigns))
    bounds = (np.tile([-4, -10, -6], len(campaigns)), np.tile([4, 0.5, 1], len(campaigns)))

    def fit(mass):
        result = least_squares(residuals, initial, bounds=bounds, args=(mass, campaigns), diff_step=1e-4)
        physical = result.x.reshape(-1, 3)
        physical[:, 0] = np.arctanh((physical[:, 0] - ENDPOINT_CENTER) / ENDPOINT_SCALE)
        return physical.ravel()

    center = fit(0.15)
    prior_sd = np.tile([0.65, 1.5, 0.65], len(campaigns))
    prior_mean = np.tile([0, -5, -1.8], len(campaigns))

    def root_counts(raw):
        physical = raw.reshape(-1, 3).copy()
        physical[:, 0] = ENDPOINT_CENTER + ENDPOINT_SCALE * np.tanh(physical[:, 0])
        return np.concatenate([2 * np.sqrt(predict(p, 0.15, c))
                               for p, c in zip(physical, campaigns, strict=True)])

    delta = 1e-5 * np.eye(len(center))
    jacobian = np.stack([(root_counts(center + shift) - root_counts(center - shift)) / 2e-5
                         for shift in delta], axis=1)
    factor = np.linalg.cholesky(np.linalg.inv(jacobian.T @ jacobian + np.diag(prior_sd**-2)))
    prior_factor = np.linalg.solve(factor, np.diag(prior_sd))
    direction = np.linalg.solve(factor, (fit(0.45) - fit(-0.15)) / 0.6)
    return {
        "center": center.tolist(),
        "factor": factor.tolist(),
        "prior_mean": np.linalg.solve(factor, prior_mean - center).tolist(),
        "prior_cov": (prior_factor @ prior_factor.T).tolist(),
        "mass_direction": direction.tolist(),
    }


def response_coefficients(campaign):
    """Convert Chebyshev interpolation at each voltage to power coefficients."""
    nodes = np.cos(np.linspace(np.pi, 0, DEGREE + 1))
    basis = chebvander(nodes, DEGREE)
    responses = campaign["response"](MASS_CENTER + MASS_SCALE * nodes)
    remaining = ENDPOINT_CENTER + ENDPOINT_SCALE * nodes[:, None] - campaign["voltage"]
    sampled = np.stack([np.interp(remaining, ENERGY_GRID, r, left=0) for r in responses])
    coefficients = []
    for values in sampled.transpose(2, 0, 1):
        cheb = np.linalg.solve(basis, np.linalg.solve(basis, values).T).T
        mass_power = np.stack([np.pad(p, (0, DEGREE + 1 - len(p)))
                               for p in (cheb2poly(col) for col in cheb.T)], axis=1)
        endpoint_power = np.stack([np.pad(p, (0, DEGREE + 1 - len(p)))
                                   for p in (cheb2poly(row) for row in mass_power)])
        # FlatPPL contracts the mass axis first.
        coefficients.extend(endpoint_power.T.tolist())
    return coefficients


def export(counts, inputs, pdf):
    raw = json.loads(Path(counts).read_text())["Campaigns"]
    inputs = json.loads(Path(inputs).read_text())
    kernels = losses_with_scattering(molecular_states(pdf), inputs)
    campaigns = []
    for index, (rows, calibration) in enumerate(zip(raw.values(), CALIBRATIONS, strict=True)):
        offset, response = campaign_response(inputs, calibration, index, kernels)
        campaigns.append(campaign_counts(rows, inputs, offset, index, response))

    data = {
        key: np.concatenate([campaign[key] for campaign in campaigns]).tolist()
        for key in ("exposure_s", "background_correction_cps", "observed", "efficiency")
    }
    data["campaign"] = [index for index, c in enumerate(campaigns, 1) for _ in c["voltage"]]
    data["beta_spectrum_coefficients"] = [row for c in campaigns for row in response_coefficients(c)]
    data["chart"] = numerical_coordinates(campaigns)
    return data


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python prepare-data.py COUNTS.json SYSTEMATICS.json 2406.13516v1.pdf")
    data = export(*sys.argv[1:])
    Path(__file__).with_name("data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
