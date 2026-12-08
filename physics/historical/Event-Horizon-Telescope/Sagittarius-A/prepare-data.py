"""Coherently average the public April 7 HOPS low-band validation snapshot."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def snapshot(path):
    data = np.genfromtxt(path, delimiter=",", dtype=None, encoding="utf-8")
    data = data[(data["f0"] >= 12.65) & (data["f0"] < 12.65 + 120 / 3600)]
    baselines = sorted(set(zip(data["f1"], data["f2"])))
    rows = []
    for left, right in baselines:
        group = data[(data["f1"] == left) & (data["f2"] == right)]
        weights = group["f7"] ** -2
        weights /= weights.sum()
        visibility = group["f5"] * np.exp(1j * np.deg2rad(group["f6"]))
        rows.append(
            (
                weights @ group["f3"],
                weights @ group["f4"],
                weights @ visibility,
                np.linalg.norm(weights * group["f7"]),
            )
        )
    u, v, visibility, noise = np.array(rows).T
    return baselines, u.real, v.real, visibility, noise.real


def prepare(path):
    baselines, u, v, visibility, noise = snapshot(path)
    stations = sorted({station for baseline in baselines for station in baseline})
    amplitude = np.sqrt(np.maximum(np.abs(visibility) ** 2 - noise**2, 0))
    # Paper IV, Equation 30. Use the 10 mJy constant refractive noise
    # variant from Paper III, normalized by the 2.4 Jy compact flux.
    variance = noise**2 + (0.02 * amplitude) ** 2 + (0.010 / 2.4) ** 2
    triangles = []
    for left, right in combinations([name for name in stations if name != "AA"], 2):
        edges = [("AA", left), (left, right), ("AA", right)]
        if all(edge in baselines for edge in edges):
            indices = [baselines.index(edge) for edge in edges]
            if np.all(amplitude[indices] > 3 * noise[indices]):
                triangles.append(indices)
    triangles = np.array(triangles)
    ab, bc, ac = triangles.T
    closure_phase = np.angle(visibility[ab] * visibility[bc] * visibility[ac].conj())
    phase_variance = np.sum(variance[triangles] / amplitude[triangles] ** 2, axis=1)

    rad_per_microarcsec = np.deg2rad(1 / (3600 * 1e6))
    angle = np.arctan2(v, u)
    position_angle = np.deg2rad(82)
    major = u * np.sin(position_angle) + v * np.cos(position_angle)
    minor = u * np.cos(position_angle) - v * np.sin(position_angle)
    # Paper II, Figure 10 in the linked arXiv version.
    scattering = np.exp(
        -(np.pi * rad_per_microarcsec) ** 2
        * ((23.6 * major) ** 2 + (12.1 * minor) ** 2)
        / (4 * np.log(2))
    )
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
