"""Extract E49a rows from the numerical SIGMA.H2_357 cross-section table."""

import json
from pathlib import Path
import sys


def select_rows(source):
    for line in Path(source).read_text(encoding="latin1").splitlines():
        fields = line.split()
        if not fields or not fields[0].isdigit():
            continue
        row, experiment, beam, scattered, angle, x, q2, _, w2, _, sigma, stat, syst = map(float, fields)
        if experiment != 1 or beam >= 17.8 or min(abs(angle - 6), abs(angle - 10)) >= 0.1:
            continue
        if x < 0.25 and q2 > 1 and w2 > 4:
            yield [int(row), beam, scattered, angle, sigma, stat, syst]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python prepare-data.py SIGMA.H2_357")
    rows = ",\n".join("  " + json.dumps(row) for row in select_rows(sys.argv[1]))
    Path(__file__).with_name("data.json").write_text("[\n" + rows + "\n]\n")
