"""Print the observed mass-bin counts from Figure 4(a) of arXiv:1207.7214.

Pass the PDF of the paper. Requires Poppler's pdftocairo.
"""

import argparse
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from statistics import linear_regression
from tempfile import TemporaryDirectory

NUMBER = re.compile(r"-?(?:\d*\.\d+|\d+)")
BLACK = "rgb(0%, 0%, 0%)"


def counts(paper: Path) -> list[int]:
    with TemporaryDirectory() as temporary:
        figure = Path(temporary) / "figure.svg"
        subprocess.run(
            ["pdftocairo", "-f", "11", "-l", "11", "-svg", paper, figure], check=True
        )
        paths = ET.parse(figure).findall(".//{*}path")

    markers: set[tuple[float, float]] = set()
    ticks: set[float] = set()
    for path in paths:
        coordinates = [float(number) for number in NUMBER.findall(path.get("d", ""))]
        xs, ys = coordinates[::2], coordinates[1::2]
        if path.get("fill") == BLACK and xs and ys:
            width, height = max(xs) - min(xs), max(ys) - min(ys)
            horizontal, vertical = min(xs) + width / 2, min(ys) + height / 2
            if (
                343 < horizontal < 520
                and 108 < vertical < 208
                and 1 < width < 3
                and 1 < height < 3
            ):
                markers.add((horizontal, vertical))
        if (
            path.get("stroke") != BLACK
            or path.get("transform") != "matrix(0.1, 0, 0, -0.1, 0, 842)"
        ):
            continue
        if len(xs) == 2 and ys[0] == ys[1]:
            vertical = 842 - 0.1 * ys[0]
            if (
                348 < min(xs) / 10 < 350
                and 5 < abs(xs[1] - xs[0]) / 10 < 7
                and 114 < vertical < 201
            ):
                ticks.add(vertical)

    if len(markers) != 30 or len(ticks) != 7:
        raise ValueError(
            f"Expected 30 count markers and seven major ticks, found {len(markers)} and {len(ticks)}"
        )
    slope, intercept = linear_regression(
        sorted(ticks, reverse=True), range(500, 3501, 500)
    )
    return [round(slope * vertical + intercept) for _, vertical in sorted(markers)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path)
    print(counts(parser.parse_args().paper))
