"""Prepare public GERDA event and exposure data and the Phase I posterior.

Pass the 2020 supplemental event list and parameter file, followed by
the PDF of arXiv:1909.02726. Poppler's pdftocairo reads the Figure S12 curve.
"""

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

NUMBER = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
MOLAR_MASS_KG = 0.075921
EXPOSURE_TO_SIGNAL = np.log(2.0) * 6.02214076e23 / MOLAR_MASS_KG * 1e-26


def vertices(path):
    return np.array(
        [float(number) for number in NUMBER.findall(path.attrib["d"])]
    ).reshape(-1, 2)


def phase_one_prior(paper):
    with TemporaryDirectory() as temporary:
        figure = Path(temporary) / "figure.svg"
        subprocess.run(
            ["pdftocairo", "-f", "37", "-l", "37", "-svg", paper, figure], check=True
        )
        paths = ET.parse(figure).findall(".//{*}path")
    blue = [path for path in paths if path.get("stroke") == "rgb(0%, 0%, 100%)"]
    points = vertices(max(blue, key=lambda path: len(path.attrib["d"])))
    increasing = np.diff(points[:, 0]) > 0
    midpoints = (points[:-1, 0] + points[1:, 0])[increasing] / 2
    # The first and second major x ticks are 0 and 2 in 10^-26 per year.
    origin, second_tick = 39.682739, 156.220164
    rate = (midpoints - origin) * 2 / (second_tick - origin)
    heights = points[:-1, 1][increasing] - 29.61662
    # Use an evenly spaced grid in the range relevant to the combined fit.
    grid = np.linspace(0.0, 8.0, 321)
    density = np.interp(grid, rate, heights)
    return np.log(density / density[0])


def prepare(events_path, partitions_path, paper):
    records = "\n".join(
        line
        for line in partitions_path.read_text().splitlines()
        if not line.startswith("#")
    )
    # The published file has trailing commas in some objects.
    partitions = json.loads(re.sub(r",\s*([}\]])", r"\1", records))
    all_partitions = [
        partition
        for detectors in partitions.values()
        for partition in detectors.values()
    ]
    total_exposure = sum(p["exposure"] for p in all_partitions)
    effective_exposure = sum(p["exposure"] * p["eff_tot"] for p in all_partitions)

    energies, efficiencies, fwhms = [], [], []
    for line in events_path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            _, time, detector, energy = line.split()
            latest = max(
                int(start)
                for start, detectors in partitions.items()
                if int(start) <= int(time) and detector in detectors
            )
            p = partitions[str(latest)][detector]
            energies.append(float(energy))
            efficiencies.append(p["eff_tot"])
            fwhms.append(p["fwhm"])

    return {
        "energy_kev": energies,
        "efficiency": efficiencies,
        "fwhm_kev": fwhms,
        "total_exposure_kg_yr": total_exposure,
        "effective_exposure_kg_yr": effective_exposure,
        "events_per_kg_yr_at_reference_rate": EXPOSURE_TO_SIGNAL,
        "phase_i_log_density_relative": phase_one_prior(paper).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("partitions", type=Path)
    parser.add_argument("phase_i_posterior_paper", type=Path)
    arguments = parser.parse_args()
    data = prepare(
        arguments.events, arguments.partitions, arguments.phase_i_posterior_paper
    )
    Path(__file__).with_name("data.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
