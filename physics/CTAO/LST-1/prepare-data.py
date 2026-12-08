"""Reduce the eight public CTAO LST-1 DL3 observations of the Crab Nebula.

Pass the directory of FITS files from Zenodo record 11445184.
Requires Gammapy 2.1, Astropy, NumPy and regions.
"""

import argparse
import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from gammapy.data import DataStore
from gammapy.datasets import SpectrumDataset
from gammapy.makers import (
    ReflectedRegionsBackgroundMaker,
    SpectrumDatasetMaker,
    WobbleRegionsFinder,
)
from gammapy.maps import MapAxis, RegionGeom
from regions import PointSkyRegion

RUN_IDS = [7253, 7254, 7255, 7256, 7274, 7275, 7276, 7277]


def reduce(directory):
    observations = DataStore.from_dir(directory).get_observations(
        RUN_IDS, required_irf="point-like"
    )
    reco_axis = MapAxis.from_energy_bounds(
        50, 30000, nbin=20, unit="GeV", name="energy"
    )
    true_axis = MapAxis.from_energy_bounds(
        15, 100000, nbin=12, per_decade=True, unit="GeV", name="energy_true"
    )
    crab = SkyCoord("05h34m31.94s", "+22d00m52.2s", frame="icrs")
    empty = SpectrumDataset.create(
        geom=RegionGeom.create(region=PointSkyRegion(crab), axes=[reco_axis]),
        energy_axis_true=true_axis,
    )
    maker = SpectrumDatasetMaker(
        containment_correction=False, selection=["counts", "exposure", "edisp"]
    )
    reflected = ReflectedRegionsBackgroundMaker(
        region_finder=WobbleRegionsFinder(n_off_regions=1)
    )
    on = np.zeros(reco_axis.nbin, dtype=int)
    off = np.zeros_like(on)
    response = np.zeros((reco_axis.nbin, true_axis.nbin))
    livetime = 0.0
    for obs in observations:
        dataset = maker.run(empty.copy(name=str(obs.obs_id)), obs)
        dataset = reflected.run(dataset, obs)
        assert np.all(dataset.alpha.data == 1), (
            f"Run {obs.obs_id} has unequal ON and OFF acceptance"
        )
        on += dataset.counts.data.ravel().astype(int)
        off += dataset.counts_off.data.ravel().astype(int)
        exposure = dataset.exposure.quantity.ravel().to_value(u.cm**2 * u.s)
        migration = dataset.edisp.get_edisp_kernel().pdf_matrix.T
        response += migration * exposure
        livetime += obs.observation_live_time_duration.to_value(u.s)

    # Integrate the spectrum over each true-energy bin before migration.
    true_edges = true_axis.edges.to_value(u.TeV)
    centers = (true_edges[1:] + true_edges[:-1]) / 2
    bin_halfwidth = np.diff(true_edges) / 2
    nodes, weights = np.polynomial.legendre.leggauss(3)
    energy = centers[:, None] + bin_halfwidth[:, None] * nodes
    quadrature_width = bin_halfwidth[:, None] * weights
    response_nodes = np.repeat(response, len(nodes), axis=1) * quadrature_width.ravel()
    return {
        "reconstructed_energy_edges_tev": reco_axis.edges.to_value(u.TeV).tolist(),
        "on": on.tolist(),
        "off": off.tolist(),
        "true_energy_tev": energy.ravel().tolist(),
        "response_cm2_s_tev": response_nodes.tolist(),
        "livetime_s": livetime,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits_directory", type=Path)
    args = parser.parse_args()
    data = reduce(args.fits_directory)
    output = Path(__file__).with_name("data.json")
    # Place each reconstructed-energy row of the folded response on its own line.
    fields = []
    for key, value in data.items():
        encoded = json.dumps(value, separators=(",", ":"))
        if key == "response_cm2_s_tev":
            encoded = (
                "[\n    " + ",\n    ".join(json.dumps(row) for row in value) + "\n  ]"
            )
        fields.append(f"  {json.dumps(key)}: {encoded}")
    output.write_text("{\n" + ",\n".join(fields) + "\n}\n")


if __name__ == "__main__":
    main()
