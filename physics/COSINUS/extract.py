"""Transcribe the three measured TES traces in COSINUS Fig. 5 (arXiv:2610.28161v1).

Download https://arxiv.org/src/2610.28161v1 and run
    python3 extract.py 2610.28161v1.tar.gz > pulses.json

Only the measured blue paths enter the data. The PDFs in the source tarball
preserve finer time coordinates than the compiled paper. These are plotted
vertices. The original acquisition streams are not in the archive.
"""

import hashlib
import json
import re
import sys
import tarfile
import zlib


def trace(pdf, dx, dy, zero):
    # Matplotlib stores the drawing commands in a compressed PDF stream.
    blue = b"0.2588235294 0.5529411765 0.8 RG"
    for start in re.finditer(rb"\bstream\r?\n", pdf):
        try:
            content = zlib.decompress(pdf[start.end():])
        except zlib.error:
            continue
        if blue in content:
            break
    else:
        raise ValueError("Missing event trace")

    # The first seven grid lines run vertically. The rest run horizontally.
    grid = re.findall(rb"0.8235294118 G(?: /DeviceRGB cs)?\n([\d.]+) ([\d.]+) m", content)
    x0 = float(grid[0][0])
    y0 = float(grid[7 + zero][1])
    sx = dx / (float(grid[1][0]) - x0)
    sy = dy / (float(grid[8 + zero][1]) - y0)
    # The legend follows the measured path. Restore time order where the
    # renderer drew nearby extrema backwards. Do not fill missing times.
    path = content.split(blue, 1)[1].split(b"\nS\n", 1)[0]
    points = re.findall(rb"([\d.]+) ([\d.]+) [ml]\b", path)
    pairs = sorted((round((float(x) - x0) * sx, 4), round((float(y) - y0) * sy, 8))
                   for x, y in points)
    times, voltage = zip(*pairs)
    assert len(set(times)) == len(times)
    return {"time_ms": times, "voltage_mv": voltage}


def extract(archive):
    # File, SHA-256, horizontal spacing (ms), vertical spacing (mV),
    # and zero-based index of the 0 mV grid line in each source figure.
    panels = [
        ("naice2", "naice2_pulse1_naice_full_A_B.pdf",
         "ce8faf83736a914b5e68e6388517af8d8a3d28e6eb726f457a227554f4979956", 50, 0.05, 0),
        ("electron", "Pulse7_naice6_naice_full_A_B.pdf",
         "bd2e26a48759a3366bee848def21ae2eef7a36376357ae1715dff20e3492fc88", 100, 0.1, 0),
        ("neutron", "pulse7_neutrons_naice6_naice_full_A_B.pdf",
         "8e397b3590d1288e43b32303a2a8fa001673dd86e4cf3e26b904bc0f9851e5e5", 100, 0.025, 2),
    ]
    data = {}
    with tarfile.open(archive, "r:*") as source:
        for name, file, digest, dx, dy, zero in panels:
            pdf = source.extractfile("pictures/" + file).read()
            if hashlib.sha256(pdf).hexdigest() != digest:
                raise ValueError("Unexpected version of " + file)
            data[name] = trace(pdf, dx, dy, zero)
    return data


if __name__ == "__main__":
    print(json.dumps(extract(sys.argv[1]), indent=2))
