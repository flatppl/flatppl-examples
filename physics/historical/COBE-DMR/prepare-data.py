"""Compress the four-year COBE DMR maps for the 7° and 10° cross-power fit.

Use the four Galactic quad-cube maps and the extended Galactic cut from
NASA LAMBDA. Pass the directory containing those files as the sole argument.
The map and cut filenames are given below.
"""

import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

# Wright et al. (1994), Table 1, 53 GHz beam window amplitudes for ell = 0..39.
BEAM = (
    np.array(
        [
            10000,
            9951,
            9855,
            9714,
            9532,
            9312,
            9058,
            8774,
            8465,
            8136,
            7791,
            7435,
            7072,
            6705,
            6338,
            5975,
            5617,
            5268,
            4929,
            4602,
            4288,
            3988,
            3703,
            3434,
            3179,
            2940,
            2717,
            2508,
            2314,
            2134,
            1967,
            1813,
            1671,
            1540,
            1420,
            1310,
            1209,
            1117,
            1033,
            956,
        ]
    )
    / 10000
)
FWHM_RAD = np.deg2rad(7)
BEAM_SIGMA = FWHM_RAD / np.sqrt(8 * np.log(2))


def load_map(path, pixels):
    with fits.open(path) as hdus:
        factor = 1000 * hdus[0].header["PLNCKCOR"]
        rows = hdus[1].data[pixels]
        np.testing.assert_array_equal(rows["PIXEL"], pixels)
        longitude = np.deg2rad(rows["GALON"].astype(float))
        latitude = np.deg2rad(rows["GALAT"].astype(float))
        positions = np.column_stack(
            (
                np.cos(latitude) * np.cos(longitude),
                np.cos(latitude) * np.sin(longitude),
                np.sin(latitude),
            )
        )
        return (
            positions,
            rows["SIGNAL"].astype(float) * factor,
            (rows["SERROR"].astype(float) * factor) ** 2,
        )


def sky_covariance(cosine, pixel_count):
    """Scale-invariant temperature covariance at Q_rms-PS = 1 µK."""
    spectrum = np.zeros(81)
    ell = np.arange(2, len(spectrum))
    beam = np.empty_like(ell, dtype=float)
    measured = ell < len(BEAM)
    beam[measured] = BEAM[ell[measured]]
    outside = ell[~measured]
    beam[~measured] = BEAM[-1] * np.exp(
        -0.5 * BEAM_SIGMA**2 * (outside * (outside + 1) - 39 * 40)
    )

    # Equal-area circular approximation to the native pixel window.
    cap_edge = 1 - 2 / pixel_count
    cap_polynomials = np.polynomial.legendre.legvander(cap_edge, len(spectrum))[0]
    pixel = (cap_polynomials[ell - 1] - cap_polynomials[ell + 1]) / (
        (2 * ell + 1) * (1 - cap_edge)
    )
    spectrum[ell] = (2 * ell + 1) * 6 / (5 * ell * (ell + 1)) * (beam * pixel) ** 2
    return np.polynomial.legendre.legval(cosine, spectrum)


def compress(source):
    cut = source / "DMR_CUSTOM_GALAXY_CUT_GAL.TXT"
    pixels = np.fromstring(cut.read_text().split("\n", 4)[4], dtype=int, sep=" ")
    maps = [
        load_map(source / f"DMR_SKYMAP_GALACTIC_{band}_4YR.FITS", pixels)
        for band in ("53A", "53B", "90A", "90B")
    ]
    positions = maps[0][0]
    signals = np.array([item[1] for item in maps])
    variances = np.array([item[2] for item in maps])
    map_53, map_90 = (signals[::2] + signals[1::2]) / 2
    noise_53, noise_90 = (variances[::2] + variances[1::2]) / 4

    x, y, z = positions.T
    modes = np.column_stack(
        (np.ones(len(x)), x, y, z, x * y, x * z, y * z, x * x - y * y, 3 * z * z - 1)
    )
    basis = np.linalg.qr(modes, mode="reduced")[0]
    projection = np.eye(len(x)) - basis @ basis.T
    cosine = np.clip(positions @ positions.T, -1, 1)
    smoother = np.exp(-0.5 * (np.arccos(cosine) / BEAM_SIGMA) ** 2)
    smoother /= smoother.sum(axis=1, keepdims=True)
    filtered = smoother - (smoother @ basis) @ basis.T
    operators = [projection / len(x), (filtered.T @ filtered) / len(x)]
    sky = sky_covariance(cosine, 6144)
    sky_products = [operator @ sky for operator in operators]

    # Wick's theorem for two cross-products of a shared Gaussian sky and
    # independent map noise. The covariance is C0 + Q² C2 + Q⁴ C4.
    covariance = np.empty((3, 2, 2))
    for i, left in enumerate(operators):
        for j, right in enumerate(operators):
            covariance[0, i, j] = np.einsum(
                "ab,ab,a,b", left, right, noise_53, noise_90, optimize=True
            )
            covariance[1, i, j] = np.einsum(
                "ab,ab,a", sky_products[i], right, noise_53 + noise_90, optimize=True
            )
            covariance[2, i, j] = 2 * np.einsum(
                "ab,ba", sky_products[i], sky_products[j]
            )
    return {
        "cross_power": [float(map_53 @ operator @ map_90) for operator in operators],
        "mean_per_amplitude_squared": [
            float(np.trace(product)) for product in sky_products
        ],
        "noise_covariance": covariance[0].tolist(),
        "mixed_covariance": covariance[1].tolist(),
        "sky_covariance": covariance[2].tolist(),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python prepare-data.py NASA_MAP_DIRECTORY")
    data = compress(Path(sys.argv[1]))
    Path(__file__).with_name("data.json").write_text(json.dumps(data, indent=2) + "\n")
