"""Combine the Daya Bay Collaboration's 21 published prompt-energy histograms.

Run with the path to the unpacked release's tsv directory. Every original
energy and count field retains its exact text. The final analysis bin edges
are copied byte for byte from the release (only the filename changes).

Daya Bay Collaboration, Full Data Release v1.0.0, CC BY 4.0
https://doi.org/10.5281/zenodo.17587229
https://creativecommons.org/licenses/by/4.0/
"""

import argparse
import bz2
import csv
from pathlib import Path
from shutil import copyfile


def copy_spectra(tsv, output):
    spectra = {}
    edges = None
    for period in ("6AD", "8AD", "7AD"):
        directory = tsv / "dayabay_dataset" / f"dayabay_ibd_spectra_{period}.tsv"
        for path in sorted(directory.glob("ibd_spectrum_*.tsv.bz2")):
            detector = path.name.split("_")[-1].split(".")[0]
            with bz2.open(path, "rt") as source:
                rows = list(csv.DictReader(source, delimiter="\t"))
            energy = [(row["E_min_MeV"], row["E_max_MeV"]) for row in rows]
            if edges is None:
                edges = energy
            elif energy != edges:
                raise ValueError(f"{path} has different energy bins")
            spectra[detector, period] = [row["N"] for row in rows]
    if edges is None or len(edges) != 240 or len(spectra) != 21:
        raise ValueError("Expected 21 detector-period spectra with 240 bins each")

    columns = sorted(spectra, key=lambda key: key[0])  # retain chronology per detector
    with (output / "prompt-spectra.wsv").open("w") as dest:
        writer = csv.writer(dest, delimiter="\t", lineterminator="\n")
        writer.writerow(["E_min_MeV", "E_max_MeV", *(f"{d}_{p}" for d, p in columns)])
        for i, (low, high) in enumerate(edges):
            writer.writerow([low, high, *(spectra[column][i] for column in columns)])
    copyfile(
        tsv / "parameters" / "final_erec_bin_edges.tsv", output / "analysis-edges.wsv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tsv", type=Path, help="directory containing dayabay_dataset and parameters"
    )
    copy_spectra(parser.parse_args().tsv, Path(__file__).parent)
