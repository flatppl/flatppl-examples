"""Recover the plotted data in Figures 6 through 8 of arXiv:2104.13798v2."""

import argparse
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

BLUE = "rgb(12.156677%, 46.665955%, 70.587158%)"
BLACK = "rgb(0%, 0%, 0%)"
FREQUENCY_TICKS_GHZ = [8.3842, 8.3844, 8.3846, 8.3848]
NUMBER = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def figure_paths(pdf, page):
    with TemporaryDirectory() as temporary:
        svg = Path(temporary) / "figure.svg"
        subprocess.run(
            ["pdftocairo", "-f", str(page), "-l", str(page), "-svg", pdf, svg],
            check=True,
        )
        return ET.parse(svg).findall(".//{*}path")


def vertices(path):
    return np.array(
        [float(number) for number in NUMBER.findall(path.attrib["d"])]
    ).reshape(-1, 2)


def coordinates(transform):
    return np.array([float(number) for number in NUMBER.findall(transform)])


def axis_ticks(paths, transform, axis):
    ticks = []
    for path in paths:
        if (
            path.get("transform") == transform
            and path.get("stroke") == BLACK
            and path.get("stroke-width") == "0.8"
        ):
            line = vertices(path)
            if (
                line.shape == (2, 2)
                and line[0, axis] == line[1, axis]
                and 0 < np.ptp(line[:, 1 - axis]) < 5
            ):
                ticks.append(line[0, axis])
    return np.array(sorted(ticks))


def error_bars(paths, power_ticks):
    bars = [
        path
        for path in paths
        if path.get("stroke") == BLUE
        and path.get("fill") == "none"
        and vertices(path).shape == (2, 2)
    ]
    transform = Counter(path.get("transform") for path in bars).most_common(1)[0][0]
    bars = np.array(
        [vertices(path) for path in bars if path.get("transform") == transform]
    )
    bars = bars[np.argsort(bars[:, 0, 0])]
    frequency = np.polyval(
        np.polyfit(axis_ticks(paths, transform, 0), FREQUENCY_TICKS_GHZ, 1),
        bars[:, 0, 0],
    )
    endpoints = np.polyval(
        np.polyfit(axis_ticks(paths, transform, 1), power_ticks, 1), bars[:, :, 1]
    )
    return frequency, endpoints.mean(axis=1), np.ptp(endpoints, axis=1) / 2


def observed_limits(paths, frequency):
    curve = max(
        (path for path in paths if path.get("stroke") == BLACK),
        key=lambda path: len(path.attrib["d"]),
    )
    transform = curve.attrib["transform"]
    markers = [
        path
        for path in paths
        if path.get("stroke") == BLACK
        and path.get("stroke-width") == "1"
        and len(vertices(path)) == 4
    ]
    # Convert the centers of the black crosses to the curve's coordinates.
    # The PDF simplifies the line between crosses and omits three vertices.
    cx, _, _, cy, dx, dy = coordinates(transform)
    centers = np.array([coordinates(path.attrib["transform"])[-2:] for path in markers])
    centers = centers[np.argsort(centers[:, 0])]
    xs = (centers[:, 0] - dx) / cx
    ys = (centers[:, 1] - dy) / cy
    marker_frequency = np.polyval(
        np.polyfit(axis_ticks(paths, transform, 0), FREQUENCY_TICKS_GHZ, 1), xs
    )
    np.testing.assert_allclose(marker_frequency, frequency, rtol=0, atol=4e-8)
    return np.polyval(
        np.polyfit(axis_ticks(paths, transform, 1), np.arange(1, 9), 1), ys
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path, help="PDF of arXiv:2104.13798v2")
    paper = parser.parse_args().paper
    raw_frequency, raw_excess, raw_sd = error_bars(
        figure_paths(paper, 10), np.arange(-2, 3)
    )
    frequency, amplitude, amplitude_sd = error_bars(
        figure_paths(paper, 12), np.arange(-6, 7, 2)
    )
    published_upper_limit = observed_limits(figure_paths(paper, 13), frequency)
    assert len(raw_frequency) == 190 and len(frequency) == 175

    fields = {
        "spectrum_frequency_ghz": raw_frequency,
        "spectrum_excess_1e4": raw_excess,
        "spectrum_sd_1e4": raw_sd,
        "scan_frequency_ghz": frequency,
        "fitted_amplitude_1e4": amplitude,
        "fitted_amplitude_sd_1e4": amplitude_sd,
        "published_a95_1e4": published_upper_limit,
    }
    # Keep the JSON arrays easy to inspect and preserve the digitized precision.
    lines = []
    for key, array in fields.items():
        values = [str(round(float(value), 9)) for value in array]
        rows = [", ".join(values[i : i + 8]) for i in range(0, len(values), 8)]
        lines.append(f"  {json.dumps(key)}: [\n    " + ",\n    ".join(rows) + "\n  ]")
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(lines) + "\n}\n"
    )


if __name__ == "__main__":
    main()
