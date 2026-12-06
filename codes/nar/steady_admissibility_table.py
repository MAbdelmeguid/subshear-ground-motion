"""Print steady Yoffe thresholds for the illustrative 3 s NAR source pulse."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steady"))

from scipy.optimize import brentq

from figure_parameters import ACCELERATION_FACTOR, TAU_S_SECONDS
from pulse_family_boundaries import peak_values
from yoffe_boundary_scaling import acceleration_time

NAR_DURATION_S = 3.0


def thresholds(speed, samples=601, *, duration_s=NAR_DURATION_S):
    """Use km and s; speed is v/c_s and peak_values expects y/(vT)."""
    v = 3.5 * speed

    def residual(distance_km, smoothing_s):
        peaks = peak_values(
            distance_km / (v * duration_s),
            speed,
            "yoffe",
            samples=samples,
            tau_s_over_T=smoothing_s / duration_s,
        )
        return peaks["ratio"] - 1

    crossing = brentq(lambda y: residual(y, TAU_S_SECONDS), 0.02, 2.0)
    # All four crossings lie within the fitted pulse family, tau_R >= 2*tau_s.
    smoothing = [brentq(lambda tau: residual(y, tau), 0.1, duration_s / 4) for y in (0.5, 0.6)]
    return crossing / (ACCELERATION_FACTOR * v * TAU_S_SECONDS), *smoothing


if __name__ == "__main__":
    print("v/c_s,y_star/L,tau_s_at_0.50_km_s,tau_s_at_0.60_km_s,T_acc_at_0.60_km_s")
    for speed in (0.60, 0.70, 0.75, 0.80):
        width, half_km, six_tenths_km = thresholds(speed)
        time_to_peak = NAR_DURATION_S * acceleration_time(six_tenths_km / NAR_DURATION_S)
        print(f"{speed:.2f},{width:.6f},{half_km:.6f},{six_tenths_km:.6f},{time_to_peak:.6f}")
