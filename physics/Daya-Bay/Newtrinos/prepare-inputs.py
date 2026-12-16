"""Prepare fixed inputs for the 25-pull Newtrinos.jl scan.

Use dayabay-model 1.8.4 with dayabay-data-official 1.0.1. The Daya Bay
Collaboration released dataset v1.0.0 under CC BY 4.0.
https://doi.org/10.5281/zenodo.17587229
https://creativecommons.org/licenses/by/4.0/

See the Daya Bay experiment and reactor flux at
https://github.com/Newtrinos-org/Newtrinos.jl/tree/54a9eb7b1fcdc9c55cc528146ab944639bcc0098/src

Only the exposure, interpolation weights, calibrations and pull maps
are fixed here. No observations, scan points or best fits enter the file.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import yaml
from dayabay_model import model_dayabay

HERE = Path(__file__).parent
DETECTORS = ("AD11", "AD12", "AD21", "AD22", "AD31", "AD32", "AD33", "AD34")
PERIODS = ("6AD", "8AD", "7AD")


def prepare():
    model = model_dayabay(process_labels=False)
    storage = model.storage
    outputs = storage["outputs"]
    parameters = storage["parameters.all"]
    data = model.path_data
    full = json.loads((HERE.parent / "full" / "detector-inputs.json").read_text())
    periods = [key for key, _ in outputs["eventscount.stages.raw"].walkitems()]

    def value(key):
        return outputs[key].data.item()

    # Retain all 21 exposures in spectra.flatppl order. See also
    # ../full/prepare-reactor-inputs.py for the common units.
    thermal = []
    snf = []
    for ad, period in periods:
        thermal.append([
            1e-42 * value(f"reactor_detector.energy_n_protons_per_cm2.R{r}.{ad}.{period}")
            for r in range(1, 7)
        ])
        scale = (1e-24 * value(f"detector.eff_livetime.{period}.{ad}")
                 * value(f"detector.n_protons.{ad}") * parameters["detector.efficiency"].value)
        snf.append([scale * value(f"reactor_detector.baseline_factor_per_cm2.R{r}.{ad}")
                    for r in range(1, 7)])

    # dayabay_flux.jl, get_flux_on_mesh, N_pulls=25. Linear fractional
    # corrections stay constant beyond the first and last nodes.
    energy = outputs["kinematics.ibd.enu"].data.ravel()
    knots = np.r_[1.925 + 0.25 * np.arange(24), 8.65]
    left = np.clip(np.searchsorted(knots, energy, side="right") - 1, 0, 23)
    fraction = (energy - knots[left]) / (knots[left + 1] - knots[left])

    # The Julia model maps the edges of whole 50 keV bins. It discards
    # deposited energies below the start of the light curve at 0.5 MeV.
    curves = outputs["detector.lsnl.curves"]
    x = curves["escint"].data
    edges = outputs["edges.energy_common"].data
    light = [np.interp(edges[10:], x, curves[f"evis_parts.{k}"].data)
             for k in ("nominal", "pull0", "pull1", "pull2", "pull3")]

    # Standard normals in detector, then reactor order. Both analyses
    # use the same marginal scales. Newtrinos includes all four NEQ
    # coordinates per reactor, even though U238 has zero correction.
    def correlation(name):
        document = yaml.safe_load((data / "parameters" / f"{name}.yaml").read_text())
        return next(iter(document["correlations"].values()))["matrix"]

    center = np.r_[full["nominal"][23:64], np.ones(54)]
    sigma = full["pull_scale"]
    scales = np.r_[sigma[2:49], sigma[67:91], np.repeat(sigma[49], 24)]
    corr = np.eye(95)
    corr[15:31, 15:31] = np.kron(np.eye(8), correlation("detector_relative"))
    corr[47:71, 47:71] = np.kron(np.eye(6), correlation("reactor_fission_fractions_scale"))
    factor = scales[:, None] * np.linalg.cholesky(corr)

    # The 61 background pulls are linear. Keep one accidental and
    # alpha-n pull per detector-period, one shared AmC pull and two
    # sets of nine hall-period pulls. The latter use the multipliers
    # in dayabay.jl background_counts, including the input rate errors.
    edges26 = np.rint(outputs["edges.energy_final"].data * 20).astype(int)
    background = np.empty((21, 26))
    response = np.zeros((21, 26, 61))
    dataset = data / "dayabay_dataset"
    names = ("accidentals", "lithium_helium", "fast_neutrons", "amc", "alpha_neutron")
    with h5py.File(dataset / "dayabay_background_rates.hdf5") as rates:
        for i, (ad, period) in enumerate(periods):
            rate = rates[period][ad]
            days = value(f"detector.eff_livetime.{period}.{ad}") / 86400
            with h5py.File(dataset / f"dayabay_background_spectra_{period}.hdf5") as spectra:
                shapes = np.array([
                    np.add.reduceat(spectra[f"spectrum_shape_{name}_{ad}"]["N"], edges26[:-1])
                    for name in names
                ])
            counts = days * rate[::2, None] * shapes
            background[i] = counts.sum(axis=0)
            site = PERIODS.index(period) * 3 + int(ad[2]) - 1
            response[i, :, i] = 0.01 * counts[0]
            response[i, :, 21 + i] = rate[9] * days * shapes[4]
            response[i, :, 42] = rate[7] * counts[3]
            response[i, :, 43 + site] = rate[3] * counts[1]
            response[i, :, 52 + site] = rate[5] * counts[2]

    return {
        "detector": [DETECTORS.index(ad) + 1 for ad, _ in periods],
        "thermal": thermal,
        "snf": snf,
        "left": left + 1,
        "fraction": np.clip(fraction, 0, 1),
        "light": light,
        "center": center,
        "factor": factor,
        "background": background.ravel(),
        "response": response.reshape(546, 61),
    }


if __name__ == "__main__":
    inputs = {k: np.asarray(v).tolist() for k, v in prepare().items()}
    HERE.joinpath("inputs.json").write_text(
        "{\n" + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in inputs.items()) + "\n}\n",
        encoding="utf-8",
    )
