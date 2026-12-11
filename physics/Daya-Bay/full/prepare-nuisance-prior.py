"""Generate the physical bounds and released Gaussian factors for the Bayesian example.

Uses detector-inputs.json from prepare-pull-fit.py and dayabay-model 1.8.4.
Daya Bay Collaboration, Full Data Release v1.0.0, CC BY 4.0.
https://doi.org/10.5281/zenodo.17587229
https://creativecommons.org/licenses/by/4.0/
https://github.com/dagflow-team/dayabay-model/blob/v1.8.4/src/dayabay_model/model_dayabay.py#L2951-L3002
"""

import json
from pathlib import Path

import numpy as np
from dayabay_model import model_dayabay
from scipy.special import log_ndtr, ndtr


def prepare(detector, storage):
    names = detector["names"][21:]
    nominal = np.array(detector["nominal"][21:])
    sigma = np.array(detector["pull_scale"])
    signed = [i for i, n in enumerate(names) if n.startswith("detector.lsnl_scale_a.")]
    detector_pair = [
        i for i, n in enumerate(names) if n.startswith("detector.detector_relative.")
    ]
    fission = [
        i
        for i, n in enumerate(names)
        if n.startswith("reactor.fission_fractions_scale.")
    ]
    truncated = [
        i for i in range(len(names)) if i not in signed + detector_pair + fission
    ]

    # Every truncated quantity except the background uncertainty offsets is
    # positive. The solar mixing amplitude also has an upper bound of one.
    lower = -nominal / sigma
    upper_tail = np.zeros(len(names))
    solar = names.index("survival_probability.SinSq2Theta12")
    upper_tail[solar] = ndtr((nominal[solar] - 1.0) / sigma[solar])

    # The release applies each signed offset linearly to several physical
    # background rates. Their joint lower bound is the largest individual bound.
    rate_nodes = list(storage["outputs.background.count"].walkvalues())
    baseline = np.array([node.data.item() for node in rate_nodes])
    for i, name in enumerate(names):
        if not name.startswith("background.uncertainty_scale"):
            continue
        p = storage["parameters.all." + name]
        p.value = nominal[i] + sigma[i]
        slope = (np.array([node.data.item() for node in rate_nodes]) - baseline) / (
            (p.value - nominal[i]) / sigma[i]
        )
        p.value = nominal[i]
        changed = slope > 0
        lower[i] = np.max(-baseline[changed] / slope[changed])

    lower_physical = np.zeros(len(names))
    offset = [
        i
        for i, name in enumerate(names)
        if name.startswith("background.uncertainty_scale")
    ]
    lower_physical[offset] = nominal[offset] + sigma[offset] * lower[offset]

    # W acts on pulls standardized by their reported marginal errors.
    # The release stores the inverse Cholesky factor of each correlation block.
    W = np.array(detector["whitener"])

    def factor(indices):
        return sigma[indices, None] * np.linalg.inv(W[np.ix_(indices, indices)])

    detector_factor = factor(detector_pair)
    if np.any(nominal[detector_pair] <= 10 * np.abs(detector_factor).sum(axis=1)):
        raise ValueError(
            "Detector scale can reach zero within the chosen ten-sigma box"
        )
    return {
        "truncated": truncated,
        "signed": signed,
        "detector_pair": detector_pair,
        "fission": fission,
        "order": np.argsort(truncated + signed + detector_pair + fission),
        "lower": lower_physical[truncated],
        "lower_standard": lower[truncated],
        "log_lower_tail": log_ndtr(lower[truncated]),
        "upper_tail": upper_tail[truncated],
        "detector_factor": detector_factor,
        "fission_factor": factor(fission),
    }


if __name__ == "__main__":
    folder = Path(__file__).parent
    detector = json.loads((folder / "detector-inputs.json").read_text())
    model = model_dayabay(concatenation_mode="detector", process_labels=False)
    data = prepare(detector, model.storage)
    for name in ("truncated", "signed", "detector_pair", "fission", "order"):
        data[name] = np.array(data[name]) + 1
    data["source"] = {
        "dataset": "Daya Bay Collaboration, Full Data Release v1.0.0",
        "doi": "https://doi.org/10.5281/zenodo.17587229",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "modifications": "Gaussian tail probabilities for physical bounds and factors of the released calibration covariance",
    }
    text = ",\n".join(
        f"  {json.dumps(key)}: {json.dumps(value, default=lambda a: a.tolist(), allow_nan=False, separators=(',', ':'))}"
        for key, value in data.items()
    )
    (folder / "nuisance-prior.json").write_text("{\n" + text + "\n}\n")
