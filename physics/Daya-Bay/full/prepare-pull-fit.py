"""Generate fixed detector, background and pull inputs for the full model.

Use dayabay-model 1.8.4 with dayabay-data-official 1.0.1 (dataset v1.0.0).
The release data are by the Daya Bay Collaboration, CC BY 4.0.
https://doi.org/10.5281/zenodo.17587229
https://doi.org/10.1103/PhysRevLett.130.161802
https://creativecommons.org/licenses/by/4.0/
https://github.com/dagflow-team/dayabay-model/tree/v1.8.4
https://github.com/dagflow-team/dayabay-analysis/blob/main/fits/fit_dayabay_iminuit_data.py
"""

import json
from pathlib import Path

import numpy as np
from dayabay_model import model_dayabay

DETECTORS = ("AD11", "AD12", "AD21", "AD22", "AD31", "AD32", "AD33", "AD34")


def fit_parameters(storage):
    free = [
        p
        for p in storage["parameters.free"].walkvalues()
        if "global_normalization" not in p.name
    ]
    pulls = [
        p
        for p in storage["parameters.constrained"].walkvalues()
        if "reactor_antineutrino" not in p.name
        and "nominal_thermal_power" not in p.name
    ]
    return free, pulls


def summed_background(outputs):
    return np.concatenate(
        [
            sum(p.data for p in outputs[f"eventscount.final.background.{ad}"].values())
            for ad in DETECTORS
        ]
    )


def period_background(outputs):
    return np.concatenate([p.data for p in outputs["eventscount.final.background"].walkvalues()])


def prepare_inputs(model):
    model.switch_data("real")
    outputs = model.storage["outputs"]
    free, pulls = fit_parameters(model.storage)
    nominal = np.array([p.value for p in free + pulls])

    # The released Gaussian constraints map physical coordinates affinely to
    # unit-normal pulls by solving with their input covariance Cholesky factor.
    # Read each column of that linear map in units of one marginal sigma.
    scales = np.array([p.sigma for p in pulls])
    whitener = np.zeros((len(pulls), len(pulls)))
    for i, par in enumerate(pulls):
        par.value = par.central + scales[i]
        offset = (par.value - par.central) / scales[i]
        whitener[:, i] = [p.normvalue / offset for p in pulls]
        par.value = par.central

    # All five backgrounds are fixed spectral templates with affine rate
    # parameters. Their response to a unit shift gives their exact coefficients.
    baseline = summed_background(outputs)
    periods = period_background(outputs)
    background = [p for p in pulls if p.name.startswith("background.")]
    response = []
    period_response = []
    for par in background:
        par.value = par.central + par.sigma
        offset = (par.value - par.central) / par.sigma
        response.append((summed_background(outputs) - baseline) / offset)
        period_response.append((period_background(outputs) - periods) / offset)
        par.value = par.central

    edges = outputs["edges.energy_common"].data
    knots = outputs["detector.lsnl.curves.escint"].data
    # Split the piecewise-linear scintillator calibration at histogram edges.
    # Each resulting segment belongs to one deposited-energy bin.
    start = knots[0]
    assert start in edges and knots[-1] >= edges[-1]
    segment_edges = np.union1d(
        knots[(knots >= start) & (knots <= edges[-1])], edges[edges >= start]
    )
    source_bin = np.searchsorted(edges, segment_edges[:-1], side="right") - 1
    curves = [
        np.interp(
            segment_edges,
            knots,
            outputs[f"detector.lsnl.curves.evis_parts.{name}"].data,
        )
        for name in ("nominal", "pull0", "pull1", "pull2", "pull3")
    ]
    iav = outputs["detector.iav.matrix_raw"].data
    return {
        "names": [p.name for p in free + pulls],
        "nominal": nominal,
        "pull_scale": scales,
        "whitener": whitener,
        "background": baseline,
        "background_response": np.array(response).T,
        "period_background": periods,
        "period_background_response": np.array(period_response).T,
        "edges": edges,
        "iav": iav,
        "iav_diagonal": iav.diagonal(),
        "iav_offdiagonal_sum": iav.sum(axis=0) - iav.diagonal(),
        "scintillator_curves": curves,
        "segment_bin": source_bin + 1,
        "segment_start": (segment_edges[:-1] - edges[source_bin]) / np.diff(edges)[source_bin],
        "segment_fraction": np.diff(segment_edges) / np.diff(edges)[source_bin],
    }


if __name__ == "__main__":
    model = model_dayabay(concatenation_mode="detector", process_labels=False)
    data = prepare_inputs(model)
    data["source"] = {
        "dataset": "Daya Bay Collaboration, Full Data Release, v1.0.0",
        "doi": "https://doi.org/10.5281/zenodo.17587229",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "model": "https://pypi.org/project/dayabay-model/1.8.4/",
        "modifications": "Affine background templates, pull transform, and segmented calibration curves",
    }
    output = Path(__file__).with_name("detector-inputs.json")
    with output.open("w", encoding="utf-8") as stream:
        stream.write("{\n")
        for i, (name, value) in enumerate(data.items()):
            if i:
                stream.write(",\n")
            stream.write(f"  {json.dumps(name)}: ")
            json.dump(
                value,
                stream,
                default=lambda a: a.tolist(),
                allow_nan=False,
                separators=(",", ":"),
            )
        stream.write("\n}\n")
