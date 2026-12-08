"""Reduce the Wind January 13–19, 2008 fast stream to structure functions.

Pass the directory with the seven WI_H0_MFI and WI_PM_3DP daily CDF files.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from cdflib import CDF, cdfepoch

# Use the 3 s cadence and retain widely spaced lags on both sides of the break.
LAG_SAMPLES = np.array(
    [
        2,
        3,
        4,
        5,
        7,
        10,
        15,
        20,
        27,
        40,
        55,
        75,
        100,
        145,
        200,
        275,
        385,
        535,
        740,
        1030,
        1430,
        1980,
        2750,
        3850,
        5350,
        7450,
        10300,
    ]
)


def nearest_indices(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    right = np.clip(np.searchsorted(source, target), 1, len(source) - 1)
    left = right - 1
    return np.where(target - source[left] < source[right] - target, left, right)


def perpendicular_power(
    field: np.ndarray, direction: np.ndarray, lag: int
) -> np.ndarray:
    difference = field[lag:] - field[:-lag]
    projection = np.sum(difference * direction, axis=1)
    return np.sum(difference**2, axis=1) - projection**2


def daily_structure(
    field_path: Path, plasma_path: Path
) -> tuple[np.ndarray, np.ndarray]:
    mag = CDF(field_path)
    plasma = CDF(plasma_path)
    time = cdfepoch.unixtime(mag.varget("Epoch3"))
    field = mag.varget("B3GSE").astype(float)
    magnetic_valid = (np.max(np.abs(field), axis=1) < 100.0) & (
        mag.varget("NUM3_PTS") > 0
    )

    plasma_time = plasma.varget("TIME")
    nearest = nearest_indices(time, plasma_time)
    velocity = plasma.varget("P_VELS")[nearest].astype(float)
    density = plasma.varget("P_DENS")[nearest].astype(float)
    plasma_valid = (
        (np.abs(time - plasma_time[nearest]) <= 1.6)
        & (plasma.varget("VALID")[nearest] > 0)
        & (density > 0.0)
        & (density < 100.0)
        & np.all(np.isfinite(velocity), axis=1)
    )
    alfven_field = (
        field * (21.812 / np.sqrt(np.where(plasma_valid, density, 1.0)))[:, None]
    )

    cumulative_field = np.vstack(
        (
            np.zeros((1, 3)),
            np.cumsum(np.where(magnetic_valid[:, None], field, 0.0), axis=0),
        )
    )
    cumulative_valid = np.r_[0, np.cumsum(magnetic_valid)]
    sum_power = []
    counts = []
    for lag in LAG_SAMPLES:
        mean_field = cumulative_field[lag + 1 :] - cumulative_field[: -lag - 1]
        magnitude = np.linalg.norm(mean_field, axis=1)
        direction = mean_field / np.where(magnitude > 0.0, magnitude, 1.0)[:, None]
        valid = (
            (
                cumulative_valid[lag + 1 :] - cumulative_valid[: -lag - 1]
                > 0.95 * (lag + 1)
            )
            & magnetic_valid[lag:]
            & magnetic_valid[:-lag]
            & plasma_valid[lag:]
            & plasma_valid[:-lag]
            & (np.abs(time[lag:] - time[:-lag] - 3.0 * lag) < 1.0)
            & (magnitude > 0.0)
        )
        sum_power.append(
            [
                perpendicular_power(alfven_field, direction, lag)[valid].sum(),
                perpendicular_power(velocity, direction, lag)[valid].sum(),
            ]
        )
        counts.append(np.count_nonzero(valid))
    return np.array(sum_power), np.array(counts)


def prepare(directory: Path) -> dict[str, list]:
    results = [
        daily_structure(
            directory / f"wi_h0_mfi_200801{day}_v05.cdf",
            directory / f"wi_pm_3dp_200801{day}_v03.cdf",
        )
        for day in range(13, 20)
    ]
    blocks, block_counts = map(np.array, zip(*results, strict=True))
    power = blocks.sum(axis=0)
    counts = block_counts.sum(axis=0)
    aggregate = np.log(power / counts[:, None])
    leave_out = np.log((power - blocks) / (counts - block_counts)[..., None])
    deviations = leave_out - leave_out.mean(axis=0)
    log_se = np.sqrt((6 / 7) * np.sum(deviations**2, axis=0))
    lag_s = 3 * LAG_SAMPLES

    # Fit well below the ~2,000 s turnover and omit the first velocity lags,
    # where quantization matters most. Refit each jackknife replicate.
    slope_weights = np.zeros_like(aggregate)
    for channel, first_lag in enumerate((6, 15)):
        band = (lag_s >= first_lag) & (lag_s <= 200)
        log_lag = np.log(lag_s[band])
        centered = log_lag - log_lag.mean()
        slope_weights[band, channel] = centered / np.sum(centered**2)
    indices = 1 + np.sum(slope_weights * aggregate, axis=0)
    slope_deviations = np.sum(slope_weights * deviations, axis=1)
    index_covariance = (6 / 7) * slope_deviations.T @ slope_deviations

    outer_band = lag_s > 200
    return {
        "outer_lag_s": lag_s[outer_band].tolist(),
        "outer_log_magnetic": aggregate[outer_band, 0].tolist(),
        "outer_log_magnetic_se": log_se[outer_band, 0].tolist(),
        "spectral_indices": indices.tolist(),
        "spectral_index_covariance": index_covariance.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cdf_directory", type=Path)
    data = prepare(parser.parse_args().cdf_directory)
    fields = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in data.items()
    ]
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(fields) + "\n}\n"
    )
