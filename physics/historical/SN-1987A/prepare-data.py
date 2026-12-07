"""Build quadrature weights from Loredo and Lamb, arXiv:astro-ph/0107260v1.

Pass the paper PDF as the only argument. Requires NumPy and pdftocairo.
"""

import json
from pathlib import Path
import sys
import subprocess
import tempfile
from xml.etree import ElementTree

import numpy as np
from numpy.polynomial.legendre import leggauss


# Detector, time (s), energy and resolution (MeV), and event background (Table III).
EVENTS = [
    [1, 0, 20, 2.9, 0.000016], [1, 0.107, 13.5, 3.2, 0.0019],
    [1, 0.303, 7.5, 2, 0.029], [1, 0.324, 9.2, 2.7, 0.012],
    [1, 0.507, 12.8, 2.9, 0.0021], [1, 0.686, 6.3, 1.7, 0.037],
    [1, 1.541, 35.4, 8, 0.000045], [1, 1.728, 21, 4.2, 0.000082],
    [1, 1.915, 19.8, 3.2, 0.000015], [1, 9.219, 8.6, 2.7, 0.015],
    [1, 10.433, 13, 2.6, 0.0019], [1, 12.439, 8.9, 1.9, 0.016],
    [1, 17.641, 6.5, 1.6, 0.038], [1, 20.257, 5.4, 1.4, 0.029],
    [1, 21.355, 4.6, 1.3, 0.028], [1, 23.814, 6.5, 1.6, 0.038],
    [2, 0, 38, 7, 0], [2, 0.412, 37, 7, 0], [2, 0.650, 28, 6, 0],
    [2, 1.141, 39, 7, 0], [2, 1.562, 36, 9, 0], [2, 2.684, 36, 6, 0],
    [2, 5.010, 19, 5, 0], [2, 5.582, 22, 5, 0],
    [3, 0, 12, 2.4, 0.00084], [3, 0.435, 17.9, 3.6, 0.0013],
    [3, 1.710, 23.5, 4.7, 0.0012], [3, 7.687, 17.6, 3.5, 0.0013],
    [3, 9.099, 20.3, 4.1, 0.0013],
]
WATER_MASS = np.array([2.14, 6.8, 0.28])


def quadrature(edges, order):
    node, weight = leggauss(order)
    width = np.diff(edges)[:, None] / 2
    points = width * (node + 1) + np.asarray(edges[:-1])[:, None]
    return points.ravel(), (width * weight).ravel()


def figure_efficiencies(pdf):
    """Recover the KII, IMB and Baksan curves from the vector strokes of Fig. 1."""
    with tempfile.TemporaryDirectory() as work:
        svg = Path(work) / 'efficiency.svg'
        subprocess.run(['pdftocairo', '-svg', '-f', '47', '-l', '47', pdf, str(svg)], check=True)
        figure = ElementTree.parse(svg)
    curves = [[]]
    for path in figure.iter():
        if path.get('stroke-width') != '12':
            continue
        _, x, y, _, end_x, end_y = path.get('d').split()
        x, y, end_x, end_y = map(float, [x, y, end_x, end_y])
        if curves[-1] and y < curves[-1][-1][0] - 1000:
            curves.append([])
        curves[-1].extend([(y, x), (end_y, end_x)])
    if len(curves) != 3:
        raise ValueError('Expected three detector curves in Figure 1.')
    # The paper scan is rotated by 90 degrees. The plot spans 60 MeV and unit efficiency.
    result = []
    for curve in curves:
        y = np.array(sorted({point[0] for point in curve}))
        sums = {t: [] for t in y}
        for t, x in curve:
            sums[t].append(x)
        x = np.array([np.mean(sums[t]) for t in y])
        result.append((60 * (y - 1274.414062) / (6943.203125 - 1274.414062),
                       np.clip((4816.796875 - x) / (4816.796875 - 1132.8125), 0, 1)))
    return result


def prepare(pdf):
    curves = figure_efficiencies(pdf)
    threshold = [energy[0] for energy, _ in curves]
    positron, weight = quadrature(sorted([0.511, *threshold, 24, 40, 60, 90, 150]), 12)
    time, time_weight = quadrature([0, 0.25, 1, 3, 8, 16, 30], 8)
    energy = positron + 1.29
    kappa = positron * np.sqrt(positron**2 - 0.511**2) / energy**2
    rate_weight = weight * kappa * energy**4 * 1.22e-5
    efficiency = np.array([np.interp(positron, knots, values, left=0) for knots, values in curves])
    # Above Fig. 1's range the IMB efficiency tends to one.
    efficiency[1, positron > 60] = np.interp(positron[positron > 60], [60, 80], [curves[1][1][-1], 1])
    exposure = efficiency * WATER_MASS[:, None] * rate_weight
    event_weights = []
    for detector, _, measured_energy, sigma, _ in EVENTS:
        weight_i = np.exp(-0.5 * ((positron - measured_energy) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))
        weight_i *= positron >= threshold[detector - 1]
        event_weights.append(WATER_MASS[detector - 1] * rate_weight * weight_i)
    return {
        'energy_mev': energy.tolist(),
        'time_s': time.tolist(),
        'time_weight': time_weight.tolist(),
        'exposure_weights': exposure.tolist(),
        'event_weights': np.asarray(event_weights).tolist(),
        'events': EVENTS,
    }


if __name__ == '__main__':
    data = prepare(sys.argv[1])
    Path(__file__).with_name('data.json').write_text(json.dumps(data, separators=(',', ':')) + '\n')
