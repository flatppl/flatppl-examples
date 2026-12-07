"""Export the fixed-source SkyLLH response from the IceCube DR1 archive.

Use SkyLLH bb24a761aec6cdd5825d837c395e2663c1b40dcc.
Pass the directory containing the extracted icecube_10year_ps directory.
The probability model and per-event likelihood are in ngc-1068.flatppl.
"""

from collections.abc import Sequence
import json
from pathlib import Path
import sys

import numpy as np
from skyllh.analyses.i3.publicdata_ps.time_integrated_ps import create_analysis
from skyllh.core.config import Config
from skyllh.core.random import RandomStateService
from skyllh.core.source_model import PointLikeSource
from skyllh.datasets.i3 import PublicData_10y_ps


def round_for_json(values: np.ndarray) -> list:
    return np.vectorize(lambda value: float(f"{value:.10g}"))(values).tolist()


def retain_signal_tracks(values: Sequence[np.ndarray], event_count: int) -> list:
    """Bound the sum of omitted node ratios while retaining every count."""
    ratios = np.asarray(values)
    maxima = np.max(np.abs(ratios), axis=0)
    order = np.argsort(maxima)
    count_to_drop = np.searchsorted(np.cumsum(maxima[order]), event_count * 1e-10, side="right")
    keep = np.ones(len(maxima), dtype=bool)
    keep[order[:count_to_drop]] = False
    return round_for_json(ratios[:, keep])


def export(repository: Path) -> dict:
    cfg = Config()
    collection = PublicData_10y_ps.create_dataset_collection(cfg=cfg, base_path=str(repository))
    datasets = collection["IC40", "IC59", "IC79", "IC86_I", "IC86_II-VII"]
    source = PointLikeSource(name="NGC 1068", ra=np.radians(40.67), dec=np.radians(-0.01), weight=1)
    analysis = create_analysis(cfg=cfg, datasets=datasets, source=source)
    test_statistic, parameters, _ = analysis.unblind(minimizer_rss=RandomStateService(seed=1))
    print(f"Reference fit {parameters}, likelihood-ratio statistic {test_statistic:.8f}")

    likelihood = analysis.llhratio
    periods = likelihood.llhratio_list
    totals = [period.tdm.n_events for period in periods]
    ratios = [[] for _ in periods]
    for gamma in (np.arange(33) + 9) / 10:
        params = analysis.pmm.create_src_params_recarray(gflp_values=np.array([0.0, gamma]))
        for result, period in zip(ratios, periods, strict=True):
            spatial_ratio = period.pdfratio.pdfratio1.get_ratio(tdm=period.tdm, src_params_recarray=params)
            # Access the energy grid before interpolation, including its two guard nodes.
            energy_ratio = period.pdfratio.pdfratio2._get_ratio_values(
                period.tdm, np.empty(0), params[["gamma"]], period.tdm.get_n_values(),
            )
            result.append(spatial_ratio * energy_ratio)

    weights = []
    slopes = []
    for gamma in np.linspace(1.0, 4.0, 61):
        params = analysis.pmm.create_src_params_recarray(gflp_values=np.array([0.0, gamma]))
        likelihood._src_detsigyield_weights_service.calculate(src_params_recarray=params)
        likelihood._ds_sig_weight_factors_service.calculate()
        values, gradients = likelihood._ds_sig_weight_factors_service.get_weights()
        weights.append(values.copy())
        slopes.append(gradients[analysis.pmm.get_gflp_idx("gamma")].copy())

    return {
        "selected_ratios": {
            f"period_{index}": retain_signal_tracks(values, total)
            for index, (values, total) in enumerate(zip(ratios, totals, strict=True), 1)
        },
        "total": totals,
        "weights": round_for_json(np.asarray(weights)),
        "weight_slopes": round_for_json(np.asarray(slopes)),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python prepare-data.py RELEASE_PARENT_DIRECTORY")
    data = export(Path(sys.argv[1]))
    Path(__file__).with_name("data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
