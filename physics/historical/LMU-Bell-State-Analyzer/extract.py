"""Read the vector plots in Carsten Schuck's 2003 LMU thesis.
https://xqp.physik.uni-muenchen.de/publications/files/theses_diplom/diplom_schuck.pdf
PDF SHA-256 be12ae16c346ecd213057a4e060275c0db9fb25bdab0fedbc0e20027db692cd7

Run 'python extract.py diplom_schuck.pdf NAME > NAME.json' with Python 3.10+
and pdftocairo 26.09.0. NAME is hong-ou-mandel or measurement-stability.
"""

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from statistics import linear_regression


def page(pdf, number):
    n = str(number)
    svg = subprocess.check_output(["pdftocairo", "-svg", "-f", n, "-l", n, pdf, "-"])
    paths = ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}path")
    strokes = (p for p in paths if p.get("stroke", "").startswith("rgb"))
    # One-based drawing order.
    return {
        i: [(float(x), float(y)) for x, y in re.findall(r"(-?[\d.]+) (-?[\d.]+)", p.get("d"))]
        for i, p in enumerate(strokes, 1)
    }


def axis(paths, dim, first, last, low, high):
    positions = [paths[i][0][dim] for i in range(first, last + 1)]
    ticks = [low + (high - low) * i / (last - first) for i in range(len(positions))]
    slope, intercept = linear_regression(positions, ticks)
    return lambda x: intercept + slope * x


def hong_ou_mandel(pdf):
    # Figs. 4.4–4.8. Each cross is a vertical and a horizontal stroke.
    # Skip the frame and the Gaussian curve preceding the crosses.
    def scan(number, first_y, last_y, maximum, first_cross, last_x, xmin, xmax):
        paths = page(pdf, number)
        rate = axis(paths, 1, first_y, last_y, 0, maximum)
        # Fig. 4.8 draws the penultimate x tick first. Use the end ticks.
        left = paths[last_y + 1][0][0]
        right = paths[last_x][0][0]
        positions, readings = [], []
        for i in range(first_cross, len(paths), 2):
            x = paths[i][0][0]
            y = paths[i + 1][0][1]
            position = xmin + (xmax - xmin) * (x - left) / (right - left)
            positions.append(5 * round(position / 5))
            readings.append(round(rate(y)))
        return positions, readings

    alignment, early = scan(75, 1, 6, 1000, 16, 13, -300, 300)
    motor, psi_minus = scan(76, 1, 9, 4000, 20, 17, 300, 1000)
    peak, psi_plus = scan(77, 1, 8, 7000, 19, 16, 300, 1000)
    plus, phi_plus = scan(78, 1, 9, 4000, 20, 17, 300, 1000)
    minus, phi_minus = scan(79, 3, 11, 4000, 20, 18, 300, 1000)
    assert motor == peak == plus == minus
    return {
        "motor_um": motor, "psi_minus": psi_minus, "psi_plus": psi_plus,
        "phi_plus": phi_plus, "phi_minus": phi_minus,
        "alignment_um": alignment, "alignment_counts": early,
    }


def measurement_stability(pdf):
    # Figs. 4.19–22. One row per prepared state, columns ordered Ψ−, Ψ+, Φ−, Φ+.
    early, late = page(pdf, 94), page(pdf, 95)
    data = {}
    for name, paths, ticks, top, magenta in [
        ("psi_minus", early, 1, 800, 21),
        ("psi_plus", early, 22, 2500, 39),
        ("phi_minus", late, 1, 600, 19),
        ("phi_plus", late, 20, 350, 39),
    ]:
        time = axis(paths, 0, magenta - 11, magenta - 5, 0, 30)
        count = axis(paths, 1, ticks, magenta - 12, 0, top)
        for label, i in zip(("pm", "pp", "fm", "fp"), (magenta, magenta - 1, magenta - 3, magenta - 2)):
            points = {round(time(x)): round(count(y)) for x, y in paths[i]}
            # The two low traces in Fig. 4.20 omit vertices on horizontal runs.
            for t in range(30):
                if t not in points:
                    right = min(s for s in points if s > t)
                    assert points[t - 1] == points[right]
                    points[t] = points[right]
            data[name + "_" + label] = [points[t] for t in range(30)]
    return data


if __name__ == "__main__":
    sources = {"hong-ou-mandel": hong_ou_mandel, "measurement-stability": measurement_stability}
    print(json.dumps(sources[sys.argv[2]](sys.argv[1]), indent=2))
