"""Extract the response and raw counts from Auger Tables V and VI.

Pass the text from pdftotext -layout on arXiv:2008.06486v2.
"""

import argparse
import json
import re
from pathlib import Path


def prepare(path: Path) -> dict[str, list]:
    text = path.read_text()
    matrix_text = text.split("Table V: Elements of the response matrix", 1)[0]
    matrix_rows = re.findall(
        r"^(\d{2}\.\d{2})\s+((?:\d\.\d* +){24}\d\.\d*) *$", matrix_text, re.MULTILINE
    )
    response = {
        float(center): [float(x) for x in row.split()] for center, row in matrix_rows
    }
    counts_text = text.split("Table VI: Spectrum data.", 1)[1]
    count_rows = re.findall(
        r"^\s*(\d{2}\.\d{2})[ \t]+(\d+)[ \t]+\d+", counts_text, re.MULTILINE
    )
    centers, counts = zip(
        *[(float(center), int(count)) for center, count in count_rows], strict=True
    )
    if len(response) != 26 or len(centers) != 20 or sum(counts) != 215_030:
        raise ValueError("Unexpected dimensions or totals in Auger Tables V and VI")
    return {
        "true_edges_eev": [10.0 ** (i / 10) for i in range(26)],
        "response": [response[center] for center in centers],
        "counts": list(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper_text", type=Path)
    data = prepare(parser.parse_args().paper_text)
    fields = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in data.items()
    ]
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(fields) + "\n}" + "\n"
    )
