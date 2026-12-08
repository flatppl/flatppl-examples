"""Extract the FIREFLy transmission spectrum and the matched CO2-free model."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def prepare(path: Path) -> dict[str, list[float]]:
    with ZipFile(path) as archive:
        with archive.open(
            "ZENODO/TRANSMISSION_SPECTRA_DATA/FIREFLY_REDUCTION.txt"
        ) as table:
            wavelength, depth, _, error = np.loadtxt(table, skiprows=1).T
        with archive.open("ZENODO/MODEL_FITS/ScCHIMERA_MODEL_noCO2.txt") as table:
            model_wavelength, model_depth = np.loadtxt(table).T
    if not np.array_equal(wavelength, model_wavelength):
        raise ValueError("The observed wavelengths differ from the model wavelengths.")
    columns = {
        "wavelength_um": wavelength,
        "depth_ppm": depth * 1e6,
        "depth_sd_ppm": error * 1e6,
        "no_co2_ppm": model_depth * 1e6,
    }
    return {name: np.round(values, 8).tolist() for name, values in columns.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    data = prepare(parser.parse_args().archive)
    fields = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in data.items()
    ]
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(fields) + "\n}\n"
    )
