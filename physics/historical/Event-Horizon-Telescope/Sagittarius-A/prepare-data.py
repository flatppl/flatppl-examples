"""Coherently average the public April 7 HOPS low-band validation snapshot.

scattering.csv records the J18 dipole visibility kernel and the refractive
RMS for these baselines. The kernel comes from eht-imaging's ScatteringModel
at the averaged (u, v) and 227.0707 GHz. The RMS comes from the collaboration's
obs_scatt_std_gauss_scaled_3599 table, interpolated at 12.65 h and divided by
2.27 Jy as in the released pre-imaging pipeline.
"""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def snapshot(path):
    data = np.genfromtxt(path, delimiter=",", dtype=None, encoding="utf-8")
    # Paper IV, Figure 33, describes a 120-second window starting at 12.65 h.
    start = 12.65
    stop = start + 120 / 3600
    data = data[(data["f0"] >= start) & (data["f0"] < stop)]
    baselines = sorted(set(zip(data["f1"], data["f2"])))
    rows = []
    for left, right in baselines:
        group = data[(data["f1"] == left) & (data["f2"] == right)]
        visibility = group["f5"] * np.exp(1j * np.deg2rad(group["f6"]))
        rows.append(
            (
                group["f3"].mean(),
                group["f4"].mean(),
                visibility.mean(),
                np.linalg.norm(group["f7"]) / len(group),
            )
        )
    u, v, visibility, noise = np.array(rows).T
    return baselines, u.real, v.real, visibility, noise.real


def prepare(path):
    baselines, u, v, visibility, noise = snapshot(path)
    stations = sorted({station for baseline in baselines for station in baseline})
    with Path(__file__).with_name("scattering.csv").open(newline="") as handle:
        calibration = {
            (row["left"], row["right"]): (float(row["kernel"]), float(row["refractive_rms"]))
            for row in csv.DictReader(handle)
        }
    scattering, refractive = np.array([calibration[baseline] for baseline in baselines]).T
    raw_amplitude = np.abs(visibility)
    amplitude = np.sqrt(np.maximum(raw_amplitude**2 - noise**2, 0))
    # Paper IV, Equation 30, in normalized flux units.
    variance = noise**2 + (0.02 * raw_amplitude) ** 2 + refractive**2
    triangles = []
    for left, right in combinations([name for name in stations if name != "AA"], 2):
        edges = [("AA", left), (left, right), ("AA", right)]
        if all(edge in baselines for edge in edges):
            triangles.append([baselines.index(edge) for edge in edges])
    triangles = np.array(triangles)
    ab, bc, ac = triangles.T
    closure_phase = np.angle(visibility[ab] * visibility[bc] * visibility[ac].conj())
    phase_variance = np.sum(variance[triangles] / amplitude[triangles] ** 2, axis=1)

    rad_per_microarcsec = np.deg2rad(1 / (3600 * 1e6))
    angle = np.arctan2(v, u)
    return {
        "radial_coordinate": np.pi * rad_per_microarcsec * np.hypot(u, v),
        "cos1": np.cos(angle),
        "sin1": np.sin(angle),
        "cos2": np.cos(2 * angle),
        "sin2": np.sin(2 * angle),
        "cos3": np.cos(3 * angle),
        "sin3": np.sin(3 * angle),
        "scattering": scattering,
        "amplitude": amplitude,
        "amplitude_sd": np.sqrt(variance),
        "left_station": np.array([stations.index(left) + 1 for left, _ in baselines]),
        "right_station": np.array([stations.index(right) + 1 for _, right in baselines]),
        "closure_ab": ab + 1,
        "closure_bc": bc + 1,
        "closure_ac": ac + 1,
        "closure_cos": np.cos(closure_phase),
        "closure_sin": np.sin(closure_phase),
        "closure_variance": phase_variance,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="ER6_SGRA_2017_097_lo_hops_netcal-LMTcal-norm_StokesI.csv")
    options = parser.parse_args()
    arrays = prepare(options.input)
    output = Path(__file__).with_name("data.json")
    output.write_text(json.dumps({key: value.tolist() for key, value in arrays.items()}, indent=2) + "\n")
