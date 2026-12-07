"""Prepare the Asimov profiles for the Lokhov–Tkachov check in neutrino-mass.flatppl.

Run with NumPy and SciPy. Uses the same count and response inputs as the
FlatPPL fit. See KATRIN arXiv:2406.13516v1, Sec. 4.4 and Fig. 18.
"""

import json
from pathlib import Path

import numpy as np
from numpy.polynomial.polynomial import polyval
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar


DIRECTORY = Path(__file__).resolve().parent
RESPONSE_RANGE = (-0.4, 1.4)
CALIBRATION_SD = 0.072
CALIBRATION_BOUND = 0.4
TRUE_MASS_SQUARED = np.linspace(0.10, 0.30, 21)


def mean_counts(coefficients, exposure, efficiency, correction, campaign, parameters, mass):
    endpoint, log_signal, log_background = parameters
    mass_coordinate = (mass - 0.5) / 0.9
    response = polyval(mass_coordinate, coefficients)
    integral = polyval(endpoint[campaign], response, tensor=False)
    signal = np.exp(log_signal[campaign]) * efficiency * np.maximum(integral, 0)
    return exposure * (signal + np.exp(log_background[campaign]) + correction)


def poisson_residual(expected, observed):
    # Evaluate the signed root deviance without losing precision near the Asimov mean.
    safe_observed = np.where(observed > 0, observed, 1)
    relative = (expected - observed) / safe_observed
    small = np.abs(relative) < 1e-4
    with np.errstate(divide="ignore"):
        deviance = np.where(
            small,
            relative**2 * (0.5 - relative / 3 + relative**2 / 4),
            relative - np.log(np.maximum(expected, np.finfo(float).tiny) / safe_observed),
        )
    deviance = np.where(observed > 0, observed * deviance, expected)
    return np.sign(expected - observed) * np.sqrt(2 * np.maximum(deviance, 0))


def calibrate(data, step=0.01):
    campaign = np.asarray(data["campaign"]) - 1
    observed = np.asarray(data["observed"])
    # Store coefficients in mass-power, endpoint-power, voltage order.
    coefficients = np.asarray(data["beta_spectrum_coefficients"]).reshape(observed.size, 11, 11).T
    exposure = np.asarray(data["exposure_s"])
    efficiency = np.asarray(data["efficiency"])
    correction = np.asarray(data["background_correction_cps"])
    initial = np.asarray(data["chart"]["center"]).reshape(-1, 3).T.copy()
    initial[0] = np.tanh(initial[0])
    lower = np.broadcast_to([[-1], [-10], [-6]], initial.shape).ravel()
    upper = np.broadcast_to([[1], [0.5], [1]], initial.shape).ravel()

    def counts(parameters, mass):
        return mean_counts(coefficients, exposure, efficiency, correction, campaign,
                           parameters.reshape(initial.shape), mass)

    def residual(parameters, mass, observations):
        expected = np.maximum(counts(parameters, mass), np.finfo(float).tiny)
        return poisson_residual(expected, observations)

    # The observed signed optimum has zero calibration penalty because the
    # calibration shift can be absorbed into the freely fitted mass squared.
    fit = least_squares(
        lambda point: residual(point[1:], point[0], observed),
        [-0.15, *initial.ravel()],
        bounds=([RESPONSE_RANGE[0], *lower], [RESPONSE_RANGE[1], *upper]),
    )
    if not fit.success:
        raise RuntimeError(fit.message)

    response_low, response_high = RESPONSE_RANGE
    response_grid = np.linspace(response_low, response_high,
                                round((response_high - response_low) / step) + 1)
    fit_low = response_low - CALIBRATION_BOUND
    fit_high = response_high + CALIBRATION_BOUND
    fit_grid = np.linspace(fit_low, fit_high, round((fit_high - fit_low) / step) + 1)
    nonpositive = fit_grid <= step / 2
    tails = []
    for true_mass in TRUE_MASS_SQUARED:
        asimov = counts(fit.x[1:], true_mass)
        deviance = []
        nuisance = fit.x[1:]
        for response_mass in response_grid:
            profile = least_squares(residual, nuisance, bounds=(lower, upper),
                                    args=(response_mass, asimov))
            if not profile.success:
                raise RuntimeError(profile.message)
            deviance.append(2 * profile.cost)
            nuisance = profile.x
        curve = CubicSpline(response_grid, deviance)

        # Profile the Gaussian calibration constraint at each signed fit mass.
        profiled = []
        for fitted_mass in fit_grid:
            def constrained_cost(response_mass):
                shift = response_mass - fitted_mass
                return curve(response_mass) + (shift / CALIBRATION_SD)**2

            bounds = (max(response_low, fitted_mass - CALIBRATION_BOUND),
                      min(response_high, fitted_mass + CALIBRATION_BOUND))
            profiled.append(minimize_scalar(constrained_cost, bounds=bounds, method="bounded").fun)
        weight = np.exp(-0.5 * np.asarray(profiled))
        tails.append(simpson(weight[nonpositive], x=fit_grid[nonpositive]) / simpson(weight, x=fit_grid))

    if not np.all(np.diff(tails) < 0) or not tails[-1] < 0.05 < tails[0]:
        raise ValueError("The Asimov grid does not bracket the 5% lower tail.")
    return {
        "true_mass_squared_ev2": TRUE_MASS_SQUARED.tolist(),
        "probability_positive_fit": (1 - np.asarray(tails)).tolist(),
        "signed_best_fit_ev2": float(fit.x[0]),
    }


if __name__ == "__main__":
    inputs = json.loads((DIRECTORY / "data.json").read_text())
    calibration = calibrate(inputs)
    (DIRECTORY / "confidence.json").write_text(json.dumps(calibration, indent=2) + "\n")
