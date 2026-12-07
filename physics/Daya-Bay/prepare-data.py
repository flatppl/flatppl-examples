"""Export the fixed response from dayabay-model 1.8.4 and analysis data 1.0.0."""

import json
from pathlib import Path

import numpy as np
from dayabay_model import model_dayabay
from numpy.polynomial.chebyshev import chebpts1
from numpy.polynomial.polynomial import polyfit
from scipy.linalg import cholesky, solve_triangular


def build_data():
    storage = model_dayabay().storage
    prediction = storage["outputs.eventscount.final.concatenated.selected"]
    counts = storage["outputs.data.real.concatenated.selected"].data.copy()
    nominal = prediction.data.copy()
    systematic = storage["outputs.covariance.covmat_syst.sum"].data.copy()

    # Linearize the 19 log flux corrections at the nominal prediction.
    flux_step = 0.001
    flux_response = np.empty((len(counts), 19))
    for index in range(19):
        parameter = storage[f"parameters.all.neutrino_per_fission_factor.spec_scale_{index:02}"]
        parameter.value = flux_step
        plus = prediction.data.copy()
        parameter.value = -flux_step
        flux_response[:, index] = (plus - prediction.data) / (2 * flux_step)
        parameter.value = 0.0

    amplitude = storage["parameters.all.survival_probability.SinSq2Theta13"]
    splitting = storage["parameters.all.survival_probability.DeltaMSq32"]
    solar_amplitude = storage["parameters.all.survival_probability.SinSq2Theta12"]
    nominal_solar_amplitude = solar_amplitude.value
    amplitude.value = 0.0
    solar_amplitude.value = 0.0
    no_oscillation = prediction.data.copy()
    solar_amplitude.value = nominal_solar_amplitude
    solar = prediction.data.copy() - no_oscillation

    # Integrate the atmospheric term with the official response at Chebyshev
    # nodes for positive mass splittings from 1.5 to 3.5 in 10^-3 eV^2.
    amplitude.value = 0.1
    solar_factor = ((1 + np.sqrt(1 - amplitude.value)) / 2) ** 2
    nodes = chebpts1(11)
    atmospheric = []
    for node in nodes:
        splitting.value = 0.001 * (2.5 + node)
        atmospheric.append(
            (prediction.data - no_oscillation - solar_factor * solar) / amplitude.value
        )
    templates = np.column_stack((solar, polyfit(nodes, atmospheric, 10).T))

    # Integrate the Gaussian flux corrections into the fixed covariance.
    flux_sd = 0.15
    lower = cholesky(
        np.diag(nominal) + systematic + flux_sd**2 * (flux_response @ flux_response.T),
        lower=True,
    )
    whitened_templates = solve_triangular(lower, templates, lower=True)
    whitened_counts = solve_triangular(lower, counts - no_oscillation, lower=True)
    # Components orthogonal to the templates contribute a constant likelihood.
    basis, response = np.linalg.qr(whitened_templates)
    signs = np.sign(np.diag(response))
    observations = signs * (basis.T @ whitened_counts)
    response = signs[:, None] * response

    return counts.astype(int), observations, response


if __name__ == "__main__":
    counts, observations, response = build_data()
    count_rows = ",\n    ".join(", ".join(map(str, row)) for row in counts.reshape(-1, 26))
    response_rows = ",\n    ".join(json.dumps(row.tolist()) for row in response)
    text = (
        "{\n"
        f'  "counts": [\n    {count_rows}\n  ],\n'
        f'  "projected_counts": {json.dumps(observations.tolist())},\n'
        f'  "projected_response": [\n    {response_rows}\n  ]\n'
        "}\n"
    )
    Path(__file__).with_name("data.json").write_text(text, encoding="utf-8")
