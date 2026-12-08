"""Prepare the GWOSC 4096 Hz, 32 s strain and SXS:BBH:0305 template.

Pass the Hanford and Livingston .txt.gz files and GW150914_4_NR_waveform.txt,
in that order. The model performs the interpolation and all inference.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import interpolate, signal

SAMPLE_RATE = 4096
FFT_SIZE = 4 * SAMPLE_RATE
REFERENCE_TIME_S = 0.42
TEMPLATE_UNIT = 1e-23


def strain_spectrum(path, frequencies, keep):
    strain = np.loadtxt(path)
    if strain.shape != (32 * SAMPLE_RATE,):
        raise ValueError(f"{path} must contain 32 seconds of 4096 Hz strain")

    event_start = 14 * SAMPLE_RATE
    event_end = 18 * SAMPLE_RATE
    before = signal.welch(strain[:event_start], SAMPLE_RATE, nperseg=FFT_SIZE)[1]
    after = signal.welch(strain[event_end:], SAMPLE_RATE, nperseg=FFT_SIZE)[1]
    psd = (before[keep] + after[keep]) / 2

    window = signal.windows.tukey(FFT_SIZE, 0.2)
    event = signal.detrend(strain[event_start:event_end]) * window
    # The one-sided PSD gives variance T*PSD/4 per real or imaginary
    # Fourier component, with an additional factor from window power.
    weight = np.sqrt((4 * SAMPLE_RATE / FFT_SIZE) / (psd * np.mean(window**2)))
    spectrum = np.fft.rfft(event)[keep] / SAMPLE_RATE
    center = 2.0 + REFERENCE_TIME_S
    spectrum = spectrum * weight * np.exp(2j * np.pi * frequencies * center)
    return spectrum, weight * TEMPLATE_UNIT


def spline_coefficients(path, full_frequencies):
    time, amplitude = np.loadtxt(path).T
    if not np.allclose(np.diff(time), 1 / SAMPLE_RATE, rtol=0, atol=1e-11):
        raise ValueError("The reference waveform must use the released 4096 Hz samples")

    def edge_taper(distance, seconds):
        return np.sin(np.pi / 2 * np.clip(distance / seconds, 0, 1))**2

    wave = amplitude * edge_taper(time - time[0], 0.1) * edge_taper(time[-1] - time, 0.015)
    spectrum = np.fft.rfft(wave, n=FFT_SIZE) * np.exp(-2j * np.pi * full_frequencies * time[0])
    spectrum /= SAMPLE_RATE * TEMPLATE_UNIT
    knots = spectrum[(full_frequencies >= 20) & (full_frequencies <= 240)]
    spline = interpolate.CubicSpline(np.arange(len(knots)), knots)
    return spline.c.real, spline.c.imag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hanford", type=Path)
    parser.add_argument("livingston", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data.json"))
    args = parser.parse_args()

    frequencies = np.fft.rfftfreq(FFT_SIZE, 1 / SAMPLE_RATE)
    keep = (frequencies >= 35) & (frequencies <= 180)
    hanford, hanford_weight = strain_spectrum(args.hanford, frequencies[keep], keep)
    livingston, livingston_weight = strain_spectrum(args.livingston, frequencies[keep], keep)
    template_real, template_imag = spline_coefficients(args.template, frequencies)
    data = {
        "frequency_hz": frequencies[keep],
        "hanford_real": hanford.real,
        "hanford_imag": hanford.imag,
        "hanford_weight": hanford_weight,
        "livingston_real": livingston.real,
        "livingston_imag": livingston.imag,
        "livingston_weight": livingston_weight,
        "template_real": template_real,
        "template_imag": template_imag,
    }
    encoded = {name: values.round(12).tolist() for name, values in data.items()}
    args.output.write_text(json.dumps(encoded, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
