"""Count logical errors from the public 105-qubit Willow archive.

Pass google_105Q_surface_code_d3_d5_d7.zip from Zenodo record 13273331.
"""

import argparse
import json
import re
from collections import defaultdict
from math import fsum, log1p
from pathlib import Path
from zipfile import ZipFile

PREDICTION = (
    "/decoding_results/libra_decoder_with_rl_optimized_prior/obs_flips_predicted.b8"
)
CONDITION = re.compile(
    r"[^/]+/(d([357])_at_[^/]+)/([XZ])/r(\d+)" + re.escape(PREDICTION)
)
CYCLES = list(range(10, 251, 20))


def patch_statistics(runs: dict[int, tuple[int, int]]) -> tuple[float, float, float]:
    time = [(cycles - 130) / 100 for cycles in CYCLES]
    shots, errors = zip(*(runs[cycles] for cycles in CYCLES), strict=True)
    failure = [k / n for k, n in zip(errors, shots, strict=True)]
    log_fidelity = [log1p(-2 * p) for p in failure]
    weights = [
        n * (1 - 2 * p) ** 2 / (4 * p * (1 - p))
        for n, p in zip(shots, failure, strict=True)
    ]
    total_weight = fsum(weights)
    time_mean = fsum(w * t for w, t in zip(weights, time, strict=True)) / total_weight
    log_fidelity_mean = (
        fsum(w * y for w, y in zip(weights, log_fidelity, strict=True)) / total_weight
    )
    centered = [
        (w, t - time_mean, y - log_fidelity_mean)
        for w, t, y in zip(weights, time, log_fidelity, strict=True)
    ]
    return (
        fsum(w * t**2 for w, t, _ in centered),
        fsum(w * t * y for w, t, y in centered),
        fsum(w * y**2 for w, _, y in centered),
    )


def prepare(path: Path) -> dict[str, list[float]]:
    patches: dict[tuple[int, str, str], dict[int, tuple[int, int]]] = defaultdict(dict)
    with ZipFile(path) as archive:
        for name in archive.namelist():
            match = CONDITION.fullmatch(name)
            if match is None:
                continue
            patch, distance, basis, cycles = match.groups()
            predictions = archive.read(name)
            measurements = archive.read(
                name.removesuffix(PREDICTION) + "/obs_flips_actual.b8"
            )
            # With one logical observable, each b8 shot occupies one byte.
            errors = sum(
                (actual ^ predicted) & 1
                for actual, predicted in zip(measurements, predictions, strict=True)
            )
            patches[int(distance), patch, basis][int(cycles)] = (
                len(measurements),
                errors,
            )
    distances = []
    statistics = []
    for (distance, patch, basis), runs in sorted(patches.items()):
        if sorted(runs) != CYCLES:
            raise ValueError(f"Unexpected cycle counts for {patch} {basis}")
        distances.append(distance)
        statistics.append(patch_statistics(runs))
    if distances != [3] * 18 + [5] * 8 + [7] * 2:
        raise ValueError("Unexpected patch and basis counts")
    time_ss, time_fidelity_sp, fidelity_ss = zip(*statistics, strict=True)
    return {
        "time_ss": list(time_ss),
        "time_fidelity_sp": list(time_fidelity_sp),
        "fidelity_ss": list(fidelity_ss),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    data = prepare(parser.parse_args().archive)
    fields = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in data.items()
    ]
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(fields) + "\n}\n"
    )
