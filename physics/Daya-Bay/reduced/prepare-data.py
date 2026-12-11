"""Export calibration matrices for the reduced fit from dayabay-model 1.8.4.

The measured spectra enter the FlatPPL model separately. Source, Daya Bay
Collaboration, full data release v1.0.0, https://doi.org/10.5281/zenodo.17587229.
"""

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
    nominal = prediction.data.copy()
    systematic = storage["outputs.covariance.covmat_syst.sum"].data.copy()

    # Linearize the 19 log flux corrections at the nominal prediction.
    flux_step = 0.001
    flux_response = np.empty((len(nominal), 19))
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
    # Components orthogonal to the templates contribute a constant likelihood.
    basis, response = np.linalg.qr(whitened_templates)
    signs = np.sign(np.diag(response))
    projection = solve_triangular(lower.T, basis * signs, lower=False).T
    response = signs[:, None] * response

    return no_oscillation, projection, response


if __name__ == "__main__":
    reference, projection, response = build_data()
    def matrix_rows(matrix):
        return ",\n    ".join(json.dumps(row.tolist()) for row in matrix)

    text = (
        "{\n"
        f'  "unoscillated": {json.dumps(reference.tolist())},\n'
        f'  "projection": [\n    {matrix_rows(projection)}\n  ],\n'
        f'  "projected_response": [\n    {matrix_rows(response)}\n  ]\n'
        "}\n"
    )
    Path(__file__).with_name("response.json").write_text(text, encoding="utf-8")
