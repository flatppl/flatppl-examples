"""Read the vector plots in Markus Weber's 2000 LMU thesis.
https://xqp.physik.uni-muenchen.de/publications/files/theses_diplom/diplom_weberm.pdf
PDF SHA-256 0dd305922f46fa30fe14c6ff6bb9dac804cad90a9cbcc410c32528d6a71a9c5d

Run 'python extract.py diplom_weberm.pdf NAME > NAME.json' with Python 3.10+
and pdftocairo 26.09.0. NAME is coherence, pulse-timing or state-translation.
"""

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from statistics import fmean, linear_regression


def page(pdf, number):
    n = str(number)
    svg = subprocess.check_output(["pdftocairo", "-svg", "-f", n, "-l", n, pdf, "-"])
    paths = ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}path")
    strokes = (p for p in paths if p.get("stroke", "").startswith("rgb"))
    # One-based drawing order. Coordinates include the Bézier control points.
    return {
        i: [(float(x), float(y)) for x, y in re.findall(r"(-?[\d.]+) (-?[\d.]+)", p.get("d"))]
        for i, p in enumerate(strokes, 1)
    }


def axis(paths, dim, first, last, low, high):
    positions = [paths[i][0][dim] for i in range(first, last + 1)]
    ticks = [low + (high - low) * i / (last - first) for i in range(len(positions))]
    slope, intercept = linear_regression(positions, ticks)
    return lambda x: intercept + slope * x


def center(points):
    # Triangles repeat the first vertex. Circles and squares are symmetric.
    if len(points) == 4:
        return tuple(map(fmean, zip(*points[:3])))
    return tuple((min(v) + max(v)) / 2 for v in zip(*points))


def coherence(pdf):
    # Fig. 4.5. The line joins successive observations at 10 µm motor steps.
    paths = page(pdf, 37)
    position = axis(paths, 0, 1, 9, 3000, 5000)
    rate = axis(paths, 1, 11, 21, 600, 1100)
    return {
        "motor_um": [10 * round(position(x) / 10) for x, _ in paths[23]],
        "rate": [round(rate(y)) for _, y in paths[23]],
    }


def timing(pdf):
    # Fig. 4.6. Read all circles and skip the red fit on path 1229.
    paths = page(pdf, 38)
    time = axis(paths, 0, 1, 13, -34, -22)
    count = axis(paths, 1, 15, 26, 0, 275)
    xs, ys = zip(*(center(paths[i]) for i in range(28, 1229)))
    return {
        "time_ns": [round(time(x), 4) for x in xs],
        "coincidences": [round(count(y)) for y in ys],
    }


def state_translation(pdf):
    positions = {}
    data = {}

    def panel(paths, xticks, yticks, **markers):
        x = axis(paths, 0, *xticks)
        y = axis(paths, 1, *yticks)
        for name, (first, last) in markers.items():
            xs, ys = zip(*(center(paths[i]) for i in range(first, last + 1)))
            positions[name] = list(map(x, xs))
            data[name + "_data"] = [round(y(v)) for v in ys]

    # Each axis gives the first and last tick paths and their values.
    # Marker ranges are inclusive. Skip fitted curves and legends.
    panel(page(pdf, 40), (1, 11, 0.5, 1.75), (13, 26, 0, 1300),  # Fig. 4.7
          h=(28, 72), v=(74, 118))
    panel(page(pdf, 42), (165, 183, 0.4, 2.2), (185, 206, 0, 2100),  # Fig. 4.8
          ch=(82, 162), cv=(1, 81))
    panel(page(pdf, 44), (1, 8, 0.5, 2.25), (10, 21, -50, 500),  # Fig. 4.10
          scan3=(23, 103), scan4=(104, 184), scan17=(185, 265), scan18=(266, 292))
    panel(page(pdf, 46), (1, 15, 0.5, 2.25), (17, 33, 0, 2000),  # Fig. 4.11
          scan7=(35, 115), scan8=(116, 196), scan9=(197, 277))

    left = page(pdf, 49)  # Fig. 4.13
    panel(left, (1, 15, 0.5, 2.25), (17, 37, 0, 2000), scan10=(39, 119), scan11=(120, 200))
    panel(left, (205, 219, 0.5, 2.25), (221, 238, 0, 2125), scan12=(240, 320), scan13=(321, 401))

    diagonal = page(pdf, 51)  # Fig. 4.15
    panel(diagonal, (1, 15, 0.5, 2.25), (17, 36, 0, 1900),
          scan16=(38, 118), scan14=(119, 197), scan15=(198, 278))
    panel(diagonal, (285, 292, 0.5, 2.25), (294, 302, 0, 2000),
          scan7b=(304, 384), scan5=(385, 465), scan6=(466, 546))

    # Average the complete grids, including repeated plots. Count each control once.
    del data["scan13_data"], data["scan16_data"], data["scan7b_data"]
    for key, size in [("first_um", 45), ("path_um", 81)]:
        grids = [xs for xs in positions.values() if len(xs) == size]
        data[key] = [round(fmean(step), 4) for step in zip(*grids)]
    grid = data["path_um"]
    for scan in ("14", "18"):
        data["path" + scan + "_um"] = [
            min(grid, key=lambda step: abs(step - x))
            for x in positions["scan" + scan]
        ]
    return data


if __name__ == "__main__":
    sources = {"coherence": coherence, "pulse-timing": timing, "state-translation": state_translation}
    print(json.dumps(sources[sys.argv[2]](sys.argv[1]), indent=2))
