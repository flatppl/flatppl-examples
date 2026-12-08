"""Summarize non-overlapping horizontal displacements from the Weeks et al. tracks.

Pass the directory containing t20156q.txt.gz, t19603q.txt.gz and t19615i.txt.gz.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SAMPLES = (
    ("t20156q.txt.gz", 100),
    ("t19603q.txt.gz", 56),
    ("t19615i.txt.gz", 8),
)


def displacement_blocks(path: Path, lag: int) -> np.ndarray:
    x, y, frame, track = np.loadtxt(path, usecols=(0, 1, 3, 4), unpack=True)
    time = frame.astype(np.int64)
    stride = int(time.max()) + lag + 1
    key = track.astype(np.int64) * stride + time
    order = np.argsort(key, kind="stable")
    key, time, x, y = key[order], time[order], x[order], y[order]
    starts = np.flatnonzero(time % lag == 0)
    ends = np.searchsorted(key, key[starts] + lag)
    valid = ends < len(key)
    starts, ends = starts[valid], ends[valid]
    paired = key[ends] == key[starts] + lag
    start, end = starts[paired], ends[paired]
    # Keep nearby particles and time windows in the same resampled block.
    block_id = np.column_stack(
        (time[start] // (3 * lag), x[start] // 15, y[start] // 15)
    )
    _, block = np.unique(block_id, axis=0, return_inverse=True)
    square = (x[end] - x[start]) ** 2
    return np.column_stack(
        (np.bincount(block), np.bincount(block, square), np.bincount(block, square**2))
    )


def log_summary(totals: np.ndarray) -> np.ndarray:
    mean_square = totals[..., 1] / totals[..., 0]
    fourth_moment = totals[..., 2] / totals[..., 0]
    return np.stack(
        (np.log(mean_square), np.log(fourth_moment / (3 * mean_square**2))), axis=-1
    )


def prepare(directory: Path) -> dict[str, list]:
    rng = np.random.default_rng(20261208)
    values = []
    covariance = np.zeros((6, 6))
    for index, (name, lag) in enumerate(SAMPLES):
        blocks = displacement_blocks(directory / name, lag)
        values.extend(log_summary(blocks.sum(axis=0)))
        sample_indices = rng.integers(len(blocks), size=(4096, len(blocks)))
        summary = log_summary(blocks[sample_indices].sum(axis=1))
        block_slice = slice(2 * index, 2 * index + 2)
        covariance[block_slice, block_slice] = np.cov(summary, rowvar=False)
    return {"log_moments": values, "covariance": covariance.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track_directory", type=Path)
    data = prepare(parser.parse_args().track_directory)
    fields = [
        f"  {json.dumps(key)}: {json.dumps(value)}" for key, value in data.items()
    ]
    Path(__file__).with_name("data.json").write_text(
        "{\n" + ",\n".join(fields) + "\n}\n"
    )
