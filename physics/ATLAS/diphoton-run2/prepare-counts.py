"""Read the unweighted data markers in ATLAS HIGG-2019-16, auxiliary figures 2a–n.

Pass a folder containing the 14 original figaux_02*.pdf files from
https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/HIGG-2019-16/
"""

from pathlib import Path
import re
import sys
import zlib


# Each plot has a different vertical scale. Values give events per major tick.
TICK_STEPS = [5, 20, 1000, 10, 50, 1000, 5, 20, 500, 10, 50, 1000, 2000, 2000]
LABELS = "U_c_high U_c_med U_c_low U_o_high U_o_med U_o_low C_c_high C_c_med C_c_low C_o_high C_o_med C_o_low U_end C_end"


def counts(path, step):
    pdf = path.read_bytes()
    # ROOT draws both panels in one compressed page stream.
    stream = max(re.findall(rb"\bstream\r?\n(.*?)endstream", pdf, re.S), key=len)
    page = zlib.decompress(stream).decode("latin1")

    # The upper panel starts at zero. Read the major ticks on its left axis.
    ticks = sorted(set(map(float, re.findall(r"106\.866 ([\d.]+) m 90\.7087 [\d.]+ l S", page))))
    scale = step * (len(ticks) - 1) / (ticks[-1] - ticks[0])

    # The lower panel comes first in the PDF. ROOT draws each filled circle
    # with two Bezier curves starting at its leftmost point.
    markers = re.findall(r"[\d.]+ ([\d.]+) m [\d. ]+c [\d. ]+c h f", page)
    values = [(float(y) - ticks[0]) * scale for y in markers[55:110]]
    if len(values) != 55 or any(abs(v - round(v)) > 0.1 for v in values):
        raise ValueError(f"Cannot resolve integer counts in {path}")
    return list(map(round, values))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    columns = [
        counts(folder / f"figaux_02{letter}.pdf", step)
        for letter, step in zip("abcdefghijklmn", TICK_STEPS, strict=True)
    ]
    with Path(__file__).with_name("counts.wsv").open("w") as out:
        print("center_gev", LABELS, file=out)
        for i, row in enumerate(zip(*columns, strict=True)):
            print(105.5 + i, *row, file=out)
