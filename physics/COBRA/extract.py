"""Read the vector plots in Oliver Schulz's 2011 COBRA thesis (doi:10.17877/DE290R-2913).

Run 'python extract.py schulz.pdf > data.json' with Python 3 and pdftocairo 26.09.0.
PDF SHA-256 9ebb8880355e76348249121853d55b8e033a60c839fbef77ae2cf7a283d90487
Only the transcription needs Poppler. The notebook reads the published rates and cell indices.
"""

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET


def vertices(path):
    return [(float(x), float(y)) for x, y in re.findall(r"[ML] ([\d.]+) ([\d.]+)", path["d"])]


def page(pdf, number):
    svg = subprocess.check_output(["pdftocairo", "-svg", "-f", number, "-l", number, pdf, "-"])
    paths = [p.attrib for p in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}path")]
    # Number stroked paths in drawing order, starting at one. Ticks calibrate each axis.
    strokes = [p for p in paths if p.get("stroke", "").startswith("rgb")]
    return paths, {i: vertices(p) for i, p in enumerate(strokes, 1)}


def spectrum(line, bins, scale):
    x0, y0 = line[0]
    width = (line[-1][0] - x0) / bins
    rates = []
    for (_, y), (x, _) in zip(line, line[1:]):
        stop = round((x - x0) / width)
        rates.extend([round((y - y0) * scale, 8)] * (stop - len(rates)))
    return rates


def search_cells(paths, frame):
    # Fig. 6.6 draws each occupied cell once. Map page positions to the 2048 × 400 grid.
    axis = next(p for p in paths if p.get("stroke", "").startswith("rgb"))
    sx, _, _, sy, tx, ty = map(float, axis["transform"][7:-1].split(","))
    x0, y0 = frame[0]
    x1, y1 = frame[2]
    dx = sx * (x1 - x0) / 2048
    dy = sy * (y1 - y0) / 400
    for p in paths:
        if "fill-rule" not in p or "stroke" in p:
            continue
        v = vertices(p)
        if len(v) != 5:
            continue
        (x, y), _, (r, t), *_ = v
        if abs(r - x - dx) > 0.01 or abs(t - y - dy) > 0.01:
            continue
        energy = 4 * round((x - tx - sx * x0) / dx)
        if 2700 <= energy < 2900:
            yield energy, round((y - ty - sy * y0) / dy)


def extract(pdf):
    _, exposure = page(pdf, "88")
    paths, depth = page(pdf, "92")
    _, rates = page(pdf, "95")

    # Fig. 6.2. Read the left edge of each plateau above zero exposure.
    x0, y0 = exposure[3][0]
    dx = (exposure[45][0][0] - x0) / 200
    dy = (exposure[83][0][1] - y0) / 7
    steps = exposure[3][2::2]
    energy, depth_bin = zip(*search_cells(paths, depth[1]))

    # Figs. 6.10 and 6.11. Both axes have 1 keV bins. Preserve the full displayed ranges.
    low = 300 / (rates[71][0][1] - rates[41][0][1])
    roi = 0.6 / (rates[140][0][1] - rates[110][0][1])
    return {
        "threshold_kev": [round((x - x0) / dx) for x, _ in steps],
        "exposure_kg_day": [round((y - y0) / dy, 8) for _, y in steps],
        "cell_kev": energy,
        "depth_bin": depth_bin,
        "low_before": spectrum(rates[3], 326, low),
        "low_after": spectrum(rates[74], 326, low),
        "roi_before": spectrum(rates[84], 212, roi),
        "roi_after": spectrum(rates[142], 212, roi),
    }


if __name__ == "__main__":
    print(json.dumps(extract(sys.argv[1]), indent=2))
