"""Bin the public SD1500 reconstructed energies as in Auger's spectrum notebook."""

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def prepare(path: Path) -> dict[str, list]:
    with (
        ZipFile(path) as archive,
        archive.open("summary/dataSummarySD1500.csv") as data,
    ):
        rows = list(csv.DictReader(io.TextIOWrapper(data)))
    by_id = {}
    for row in sorted(rows, key=lambda row: int(row["sdid"]) if row["sdid"] else 0):
        energy = float(row["sd_energy"] or "nan")
        exposure = float(row["sd_exposure"] or "nan")
        if energy > 2.5 and exposure > 0.0:
            by_id.setdefault(row["id"], energy)
    edges = 10.0 ** np.linspace(0.4, 2.4, 21)
    counts, _ = np.histogram(list(by_id.values()), edges)
    return {"edges_eev": edges.tolist(), "counts": counts.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary_archive", type=Path)
    data = prepare(parser.parse_args().summary_archive)
    fields = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in data.items()
    ]
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(fields) + "\n}\n"
    )
