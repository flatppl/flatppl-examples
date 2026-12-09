"""Prepare public GERDA Phase II event and exposure data.

Pass the 2020 supplemental event list and parameter file.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

MOLAR_MASS_KG = 0.075921
EXPOSURE_TO_SIGNAL = np.log(2.0) * 6.02214076e23 / MOLAR_MASS_KG * 1e-26


def prepare(events_path, partitions_path):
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
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("partitions", type=Path)
    arguments = parser.parse_args()
    data = prepare(arguments.events, arguments.partitions)
    Path(__file__).with_name("data.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
