"""Read vector plots from two COBRA publications.

Run 'python extract.py PDF NAME > NAME.json' with Python 3.10+ and pdftocairo 26.09.0.

Oliver Schulz's 2011 thesis (doi:10.17877/DE290R-2913)
Use schulz.pdf with data (default), polaris, amplifier-resolution,
thorium-calibration, energy-resolution or wavelet-compression.
PDF SHA-256 9ebb8880355e76348249121853d55b8e033a60c839fbef77ae2cf7a283d90487

J. V. Dawson et al. (https://arxiv.org/pdf/0901.0996)
Use 0901.0996.pdf with cadmium-113-beta.
PDF SHA-256 6919c28cc3c530850ed8713964e3666196b091a9742c750be293ba8575c4b491

Only the transcription needs Poppler. The notebooks use the saved data.
"""

import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from statistics import linear_regression


def vertices(path):
    return [(float(x), float(y)) for x, y in re.findall(r"[ML] ([\d.]+) ([\d.]+)", path["d"])]


def page(pdf, number):
    svg = subprocess.check_output(["pdftocairo", "-svg", "-f", number, "-l", number, pdf, "-"])
    paths = [p.attrib for p in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}path")]
    # Number stroked paths in drawing order, starting at one. Ticks calibrate each axis.
    strokes = [p for p in paths if p.get("stroke", "").startswith("rgb")]
    return paths, {i: vertices(p) for i, p in enumerate(strokes, 1)}


def spectrum(line, bins, scale, zero=None):
    x0, y0 = line[0]
    if zero is not None:
        y0 = zero
    width = (line[-1][0] - x0) / bins
    rates = []
    for (_, y), (x, _) in zip(line, line[1:]):
        stop = round((x - x0) / width)
        rates.extend([round((y - y0) * scale, 8)] * (stop - len(rates)))
    return rates


def counts(paths, line, bins, bottom, top, value):
    zero = paths[bottom][0][1]
    scale = value / (paths[top][0][1] - zero)
    return [round(n) for n in spectrum(paths[line], bins, scale, zero)]


def polaris(pdf):
    # Fig. 3.10. Main panel: 400 bins of 10 keV, 4.32 kg days.
    _, s = page(pdf, "38")
    x0 = s[1535][0][0]
    dx = (s[1575][0][0] - x0) / 400
    decade = (s[1625][0][1] - s[1580][0][1]) / 5
    # The lowest occupied level is 1 / (10 * 4.32) counts/keV/kg/day.
    one = s[1531][0][1]

    def events(start, stop):
        bins = [0] * 400
        for i in range(start, stop, 5):
            x, y = s[i][1]  # center of the error bars
            bins[round((x - x0) / dx - 0.5)] = round(10 ** ((y - one) / decade))
        return bins

    # Inset: the clustered trace clips at 5.25. Read the full fiducial trace.
    return {
        "uncut": events(1627, 3627),
        "clustered": events(94, 1534),
        "fiducial": counts(s, 3629, 400, 3673, 3698, 5),
    }


def thorium(pdf):
    # Fig. 4.22. Read only the energy coordinates of the seven calibration markers.
    _, s = page(pdf, "62")
    dx = (s[174][0][0] - s[154][0][0]) / 2000
    reference = sorted(round(500 + (x - s[154][0][0]) / dx, 1) for x, _ in s[227][1::2])

    # The main spectrum is logarithmic from the 10 to the 100,000 tick.
    scale = 4 / (s[79][0][1] - s[43][0][1])
    main = [round(10 ** (1 + y)) for y in spectrum(s[3], 504, scale, s[43][0][1])]
    inset = counts(s, 82, 96, 109, 150, 200)

    def edges(line, left, right, energy, span, bins):
        dx = (s[right][0][0] - s[left][0][0]) / span
        start = energy + (s[line][0][0] - s[left][0][0]) / dx
        width = (s[line][-1][0] - s[line][0][0]) / (dx * bins)
        return [round(start + i * width, 3) for i in range(bins + 1)]

    wide = edges(3, 5, 25, 500, 2000, 504)
    zoom = edges(82, 87, 97, 2400, 200, 96)
    data = {"reference_kev": reference, "line": [], "lower_kev": [], "upper_kev": [], "counts": []}
    # Zero-based, half-open bin ranges. Use only the inset for the last peak.
    windows = [(15, 26), (65, 78), (78, 91), (105, 119), (129, 144), (261, 283), (62, 96)]
    for i, (start, stop) in enumerate(windows, 1):
        axis, hist = (wide, main) if i < 7 else (zoom, inset)
        data["line"].extend([i] * (stop - start))
        data["lower_kev"].extend(axis[start:stop])
        data["upper_kev"].extend(axis[start + 1:stop + 1])
        data["counts"].extend(hist[start:stop])
    return data


def cadmium(pdf):
    # Dawson et al., Fig. 3. Each panel starts with two copies of its frame.
    _, s = page(pdf, "12")
    frames = [i for i, p in s.items() if len(p) == 5][::2]
    detectors = [2, 3, 5, 7, 8, 9, 10, 11, 12, 14, 15]
    tick_steps = [50, 50, 50, 100, 100, 50, 100, 50, 50, 50, 100]
    data = {"detector": [], "energy": [], "rate": [], "error": []}
    for i, (frame, detector, step) in enumerate(zip(frames, detectors, tick_steps)):
        left, right = s[frame][0][0], s[frame][2][0]
        # The first long horizontal stroke after the error bars is the x axis.
        axis = next(j for j in range(frame + 2, len(s)) if s[j][-1][0] - s[j][0][0] > 1000)
        end = frames[i + 1] if i + 1 < len(frames) else len(s) + 1
        ticks = sorted({
            p[0][1] for p in (s[j] for j in range(axis + 1, end))
            if len(p) == 2 and abs(p[1][0] - left) < 1 and p[0][0] - p[1][0] > 30
        })
        slope, intercept = linear_regression(ticks, [n * step for n in range(len(ticks))])
        # Each bin has two vertical half-bars, then two horizontal half-bars.
        # The frame spans 167 bins of 3 keV. Retain the fit ranges from Table 5.
        for j in range(frame + 2, axis, 4):
            x = s[j][0][0]
            energy = 1.5 + 3 * round(167 * (x - left) / (right - left) - 0.5)
            if (150 if detector in (10, 11) else 100) <= energy <= 350:
                y = s[j + 2][0][1]
                ends = [v for _, v in s[j] + s[j + 1]]
                data["detector"].append(detector)
                data["energy"].append(energy)
                data["rate"].append(round(slope * y + intercept, 3))
                data["error"].append(round(slope * (max(ends) - min(ends)) / 2, 3))
    return data


def amplifier(pdf):
    # Fig. 4.18. Each histogram has its own bin edges. Ticks span 1998 to 2002.
    _, s = page(pdf, "59")
    x0 = s[5][0][0]
    dx = (s[45][0][0] - x0) / 4
    data = {}
    for name, line in [("direct", 94), ("gain1", 90), ("gain20", 3)]:
        data[name] = counts(s, line, 100, 50, 82, 1600)
        ends = s[line][0], s[line][-1]
        data[name + "_range"] = [round(1998 + (x - x0) / dx, 2) for x, _ in ends]
    return data


def photopeak(pdf):
    # Fig. 4.23. The two panels show the same events at different horizontal scales.
    _, s = page(pdf, "63")
    zoom = counts(s, 84, 45, 114, 144, 600)
    assert zoom == counts(s, 3, 791, 47, 77, 600)[640:685]
    return {"counts": zoom}


def wavelet(pdf):
    # Figs. 4.31 and 4.33. Both comparisons use the same calibration run.
    _, errors = page(pdf, "72")
    _, energy = page(pdf, "73")
    data = {}
    for factor, line in [(10, 3), (20, 91)]:
        histogram = counts(errors, line, 256, 57, 87, 3000)
        occupied = [i for i, n in enumerate(histogram, 1) if n]
        data[f"bins_{factor}"] = occupied
        data[f"counts_{factor}"] = [histogram[i - 1] for i in occupied]
    data["original"] = counts(energy, 3, 805, 48, 78, 600)
    data["compressed"] = counts(energy, 83, 805, 48, 78, 600)
    return data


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
    sources = {
        "data": extract,
        "cadmium-113-beta": cadmium,
        "polaris": polaris,
        "thorium-calibration": thorium,
        "amplifier-resolution": amplifier,
        "energy-resolution": photopeak,
        "wavelet-compression": wavelet,
    }
    read = sources[sys.argv[2] if len(sys.argv) > 2 else "data"]
    print(json.dumps(read(sys.argv[1]), indent=2))
