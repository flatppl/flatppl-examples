"""Export the detector response for Eq. (2) of PRL 130, 161802 (2023).

Use dayabay-model 1.8.4 and dayabay-data-official 1.0.1. The Daya Bay
Collaboration released dataset v1.0.0 under CC BY 4.0.
https://doi.org/10.5281/zenodo.17587229
https://github.com/dagflow-team/dayabay-model/tree/v1.8.4

The response uses the release's nominal parameters. It does not use
the observed IBD counts, confidence surface or archived fit.
"""

import json
from pathlib import Path

import numpy as np
from dayabay_model import model_dayabay
from numpy.polynomial.chebyshev import chebpts1
from numpy.polynomial.polynomial import polyfit
from scipy.linalg import cholesky, solve_triangular


def build_response():
    storage = model_dayabay().storage
    prediction = storage["outputs.eventscount.final.concatenated.selected"]
    nominal = prediction.data.copy()
    covariance = np.diag(nominal) + storage["outputs.covariance.covmat_syst.sum"].data
    amplitude = storage["parameters.all.survival_probability.SinSq2Theta13"]
    splitting = storage["parameters.all.survival_probability.DeltaMSq32"]
    solar = storage["parameters.all.survival_probability.DeltaMSq21"]
    solar_nominal = solar.value
    nodes = chebpts1(11)

    def templates():
        amplitude.value = 0.0
        solar.value = solar_nominal
        solar_only = prediction.data.copy()
        solar.value = 0.0
        base = prediction.data.copy()
        # With dm21 = 0 both fast frequencies coincide. Their weights
        # sum to one, giving exactly the atmospheric term of Eq. (2).
        amplitude.value = 0.1
        atmospheric = []
        for x in nodes:
            splitting.value = 0.001 * (2.5 + x)
            atmospheric.append((prediction.data - base) / amplitude.value)
        return np.column_stack((base, solar_only - base, polyfit(nodes, atmospheric, 10).T))

    reference = templates()
    # Linearize the log corrections at zero. Retain the complete
    # oscillation dependence of each derivative. See model_dayabay.py,
    # lines 1679–1738, for the release's exponential interpolation.
    columns = [reference[:, 1:]]
    step = 0.001
    for i in range(19):
        knot = storage[f"parameters.all.neutrino_per_fission_factor.spec_scale_{i:02}"]
        knot.value = step
        plus = templates()
        knot.value = -step
        minus = templates()
        knot.value = 0.0
        columns.append((plus - minus) / (2 * step))

    lower = cholesky(covariance, lower=True)
    white = solve_triangular(lower, np.column_stack(columns), lower=True)
    u, singular, _ = np.linalg.svd(white, full_matrices=False)
    # Compress only the response. A basis rotation leaves the whitened
    # noise independent. The omitted singular values are below 1e-6.
    assert singular[136] < 1e-6
    basis = u[:, :136]
    projection = solve_triangular(lower.T, basis, lower=False).T
    return reference[:, 0], projection, basis.T @ white


if __name__ == "__main__":
    base, projection, response = build_response()

    def rows(matrix):
        return ",\n    ".join(json.dumps(row.tolist()) for row in matrix)

    Path(__file__).with_name("effective-response.json").write_text(
        "{\n"
        f'  "unoscillated": {json.dumps(base.tolist())},\n'
        f'  "projection": [\n    {rows(projection)}\n  ],\n'
        f'  "response": [\n    {rows(response)}\n  ]\n'
        "}\n",
        encoding="utf-8",
    )
