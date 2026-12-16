"""Generate fixed inputs for the full Daya Bay reactor spectrum.

Run with dayabay-model 1.8.4 and dayabay-data-official 1.0.1 (dataset 1.0.0).
The release data are by the Daya Bay Collaboration, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
https://doi.org/10.5281/zenodo.17587229

The script evaluates fixed branches of the released model to form weighted
quadrature templates and exposures per detector and detector-period.
https://pypi.org/project/dayabay-model/1.8.4/
https://github.com/dagflow-team/dayabay-model/blob/v1.8.4/src/dayabay_model/model_dayabay.py#L2245-L2552
https://github.com/dagflow-team/dgm-reactor-neutrino/blob/v0.4.3/src/dgm_reactor_neutrino/nue_survival_probability.py#L26-L69
"""

import json
from pathlib import Path

import numpy as np
from dayabay_model import model_dayabay

DETECTORS = ("AD11", "AD12", "AD21", "AD22", "AD31", "AD32", "AD33", "AD34")
REACTORS = ("R1", "R2", "R3", "R4", "R5", "R6")
ISOTOPES = ("U235", "U238", "Pu239", "Pu241")
N_BINS = 240
N_QUADRATURE = 15


def reactor_inputs(storage):
    """Read the fixed quadratures, spectra, and reactor-detector exposures."""
    outputs = storage.get_dict("outputs")
    parameters = storage.get_dict("parameters.all")

    def scalar(key):
        return outputs[key].data.item()

    # Each deposited-energy bin has 5 energy × 3 angle Gauss–Legendre nodes.
    integrator = storage["nodes.kinematics.integral.nu_main.R1.U235.AD11"]
    weights = integrator.inputs["weights"].data
    energy = outputs["kinematics.ibd.enu"].data.ravel()
    # Include the oscillation phase's 1/4 and the baseline's metres-to-km factor.
    inverse_energy = (
        0.00025
        * parameters["conversion.survival_probability_argument_factor"].value
        / energy
    )
    ibd = (outputs["kinematics.ibd.crosssection_jacobian"].data * weights).ravel()

    edges = outputs[
        "reactor_antineutrino.spectrum_free_correction.spec_model_edges"
    ].data
    left = np.searchsorted(edges, energy, side="right") - 1
    left = np.clip(left, 0, len(edges) - 2)
    fraction = (energy - edges[left]) / (edges[left + 1] - edges[left])

    # The factors of 1e42 cancel between the templates and exposures. SNF
    # spectra are rates, so their scaling also absorbs the different units.
    main = [
        1e42
        * ibd
        * outputs[
            f"reactor_antineutrino.part.neutrino_per_fission_per_MeV_main.{isotope}"
        ].data.ravel()
        for isotope in ISOTOPES
    ]
    neq = [
        1e42
        * ibd
        * parameters["reactor.neq_factor"].value
        * outputs[
            f"reactor_antineutrino.part.neutrino_per_fission_per_MeV_neq_nominal.{isotope}"
        ].data.ravel()
        for isotope in ISOTOPES
        if isotope != "U238"
    ]
    snf = [
        1e24
        * ibd
        * parameters["reactor.snf_factor"].value
        * outputs[
            f"reactor_antineutrino.snf_antineutrino.neutrino_per_second_snf.{reactor}"
        ].data.ravel()
        for reactor in REACTORS
    ]

    active = outputs.get_dict("eventscount.stages.raw")
    thermal_exposure = []
    snf_exposure = []
    period_thermal = []
    period_snf = []
    baselines = []
    for detector in DETECTORS:
        periods = [key[0] for key, _ in active.get_dict(detector).walkitems()]
        protons = scalar(f"detector.n_protons.{detector}")
        efficiency = parameters["detector.efficiency"].value
        livetime = sum(scalar(f"detector.eff_livetime.{p}.{detector}") for p in periods)
        for period in periods:
            period_thermal.append([
                1e-42 * scalar(f"reactor_detector.energy_n_protons_per_cm2.{r}.{detector}.{period}")
                for r in REACTORS
            ])
            scale = (1e-24 * scalar(f"detector.eff_livetime.{period}.{detector}")
                     * protons * efficiency)
            period_snf.append([
                scale * scalar(f"reactor_detector.baseline_factor_per_cm2.{r}.{detector}")
                for r in REACTORS
            ])
        thermal_exposure.append(
            [
                1e-42
                * sum(
                    scalar(
                        f"reactor_detector.energy_n_protons_per_cm2.{r}.{detector}.{p}"
                    )
                    for p in periods
                )
                for r in REACTORS
            ]
        )
        snf_exposure.append(
            [
                1e-24
                * livetime
                * protons
                * efficiency
                * scalar(f"reactor_detector.baseline_factor_per_cm2.{r}.{detector}")
                for r in REACTORS
            ]
        )
        baselines.append(
            [parameters[f"baseline.{detector}.{r}"].value for r in REACTORS]
        )

    return {
        "inverse_energy": inverse_energy.reshape(N_BINS, N_QUADRATURE).tolist(),
        # The first spectrum correction is coordinate 3 in the released fit.
        "spectrum_left": (left + 3).tolist(),
        "spectrum_fraction": fraction.tolist(),
        "main": np.stack(main).reshape(-1, N_BINS, N_QUADRATURE).tolist(),
        "neq": np.stack(neq).reshape(-1, N_BINS, N_QUADRATURE).tolist(),
        "snf": np.stack(snf).reshape(-1, N_BINS, N_QUADRATURE).tolist(),
        "fission_fractions": [
            parameters[f"reactor.fission_fractions.{i}"].value for i in ISOTOPES
        ],
        "baselines": baselines,
        "thermal_exposure": thermal_exposure,
        "snf_exposure": snf_exposure,
        "period_thermal": period_thermal,
        "period_snf": period_snf,
    }


if __name__ == "__main__":
    model = model_dayabay(concatenation_mode="detector", process_labels=False)
    model.switch_data("real")
    data = reactor_inputs(model.storage)
    data["source"] = {
        "dataset": "Daya Bay Collaboration, Full Data Release, v1.0.0",
        "doi": "https://doi.org/10.5281/zenodo.17587229",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "model": "https://pypi.org/project/dayabay-model/1.8.4/",
        "modifications": "Weighted quadrature templates and exposures by detector and period",
    }
    destination = Path(__file__).with_name("reactor-inputs.json")
    destination.write_text(
        "{\n"
        + ",\n".join(
            f"  {json.dumps(key)}: {json.dumps(value, separators=(',', ':'), allow_nan=False)}"
            for key, value in data.items()
        )
        + "\n}\n",
        encoding="utf-8",
    )
