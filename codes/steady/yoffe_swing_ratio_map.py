"""Standalone full-pulse swing map; does not modify manuscript sources.

R_sw=(max vx-min vx)/(max vy-min vy), using both signed lobes and the
zero-velocity limits as t tends to either infinity. Search intervals grow
with distance and are checked by doubling their extent and time resolution.
No threshold q, finite arrival window, FD simulation, or TeX build is used.
"""

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from figure_parameters import ACCELERATION_FACTOR, L_OVER_vT, TAU_S_OVER_T, physical_parameters
import pulse_family_boundaries as family
from regularized_yoffe_smoothing_comparison import DATA as PEAK_MAP, direct_velocity

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/yoffe_swing_ratio_map.npz"
REPORT = DATA.with_suffix(".json")


def swing_case(speed, height, refinement=1, extent_factor=1):
    return pulse_extrema(speed, height * L_OVER_vT, TAU_S_OVER_T, refinement, extent_factor)


def pulse_extrema(speed, eta, h, refinement=1, extent_factor=1):
    """Signed extrema of the steady pulse for eta=y/(vT) and h=tau_s/T."""
    extent = max(5.0, 8 * eta) * extent_factor
    a = np.sqrt(1 - speed**2) * eta
    offsets = np.geomspace(max(a * 0.02, 1e-10), max(0.1, 2 * eta), 40 * refinement)
    t = np.unique(
        np.r_[
            np.linspace(-extent, -0.5, 500 * refinement + 1),
            np.linspace(-0.5, 0.5, 4096 * refinement + 1),
            np.linspace(0.5, 1 + extent, 1000 * refinement + 1),
            np.concatenate(
                [b + np.r_[-offsets, 0, offsets] for b in [0, h, 2 * h, 1 - 2 * h, 1 - h, 1]]
            ),
        ]
    )
    t = np.unique(np.round(t[(t >= -extent) & (t <= 1 + extent)], 12))
    fields = family.velocity(-t, eta, speed, "yoffe", tau_s_over_T=h)
    minima, maxima, tmin, tmax = [], [], [], []
    for values in fields:
        f = CubicSpline(t, values)
        roots = f.derivative().roots(extrapolate=False)
        candidates = np.unique(np.r_[t[0], roots[(roots > t[0]) & (roots < t[-1])], t[-1]])
        # The steady solution decays to zero outside the pulse; include those
        # limiting values without truncating a one-sided component's swing.
        vals = np.r_[f(candidates), 0.0]
        imin, imax = int(np.argmin(vals)), int(np.argmax(vals))
        for index in [imin, imax]:
            if index < len(candidates):
                assert 0 < index < len(candidates) - 1, (speed, eta, h, "extremum at search edge")
        minima.append(float(vals[imin]))
        maxima.append(float(vals[imax]))
        tmin.append(float(candidates[imin]) if imin < len(candidates) else None)
        tmax.append(float(candidates[imax]) if imax < len(candidates) else None)
    swings = np.asarray(maxima) - minima
    peaks = np.maximum(np.abs(minima), np.abs(maxima))
    assert np.all(swings > 0)
    return dict(
        swing_ratio=float(swings[0] / swings[1]),
        peak_ratio=float(peaks[0] / peaks[1]),
        minima=minima,
        maxima=maxima,
        t_min_over_T=tmin,
        t_max_over_T=tmax,
        search_interval_over_T=[-extent, 1 + extent],
    )


def compute():
    with np.load(PEAK_MAP) as peak_map:
        # Use the same speed and distance grid as the peak map and add y/L = 0.01.
        speeds = peak_map["speed_over_cs"][:-1]
        distances = peak_map["y_over_v_tau_s"] / ACCELERATION_FACTOR
        keep = distances >= 0.01
        heights = np.r_[0.01, distances[keep]]
        first_row = [family.peak_values(0.01 * L_OVER_vT, speed, "yoffe")["ratio"] for speed in speeds]
        cached_peaks = np.vstack([first_row, peak_map["peak_ratio_fp_over_fn"][0, keep, :-1]])
    shape = (len(heights), len(speeds))
    ratios = np.empty(shape)
    peaks = np.empty(shape)
    minima = np.empty((*shape, 2))
    maxima = np.empty((*shape, 2))
    for j, speed in enumerate(speeds):
        for i, height in enumerate(heights):
            r = swing_case(float(speed), float(height))
            ratios[i, j] = r["swing_ratio"]
            peaks[i, j] = r["peak_ratio"]
            minima[i, j] = r["minima"]
            maxima[i, j] = r["maxima"]
        if (j + 1) % 12 == 0 or j + 1 == len(speeds):
            print(f"Swing map: {j + 1}/{len(speeds)} speed columns", flush=True)
    peak_error = float(np.max(abs(peaks / cached_peaks - 1)))
    assert peak_error < 0.001, peak_error
    checks = []
    for speed in [0.1, 0.6, 0.9, 0.999]:
        for height in [0.01, 0.1, 0.5, 3.0, float(heights[-1])]:
            a = swing_case(speed, height)
            b = swing_case(speed, height, refinement=2, extent_factor=2)
            error = abs(a["swing_ratio"] / b["swing_ratio"] - 1)
            assert error < 0.0001, (speed, height, error)
            checks.append(dict(speed_over_cs=speed, y_over_L=height, relative_ratio_change=error))
    kernel_checks = []
    for speed, height in [(0.1, 0.01), (0.6, 0.5), (0.9, 0.05), (0.999, 0.01), (0.9, 30.0)]:
        r = swing_case(speed, height, refinement=2)
        actual = []
        for i in range(2):
            pair = []
            for key in ["t_min_over_T", "t_max_over_T"]:
                t = r[key][i]
                pair.append(
                    0.0
                    if t is None
                    else float(direct_velocity(-t, height * L_OVER_vT, speed, TAU_S_OVER_T)[i])
                )
            actual.append(pair[1] - pair[0])
        error = abs((actual[0] / actual[1]) / r["swing_ratio"] - 1)
        assert error < 0.0001, (speed, height, error)
        kernel_checks.append(dict(speed_over_cs=speed, y_over_L=height, relative_ratio_error=error))

    sections = []
    for speed in [0.1, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        vals = np.array([swing_case(speed, float(y))["swing_ratio"] - 1 for y in heights])
        idx = np.flatnonzero(vals[:-1] * vals[1:] < 0)
        crossings = []
        for i in idx:
            root = float(
                brentq(
                    lambda y: swing_case(speed, y, refinement=2)["swing_ratio"] - 1,
                    heights[i],
                    heights[i + 1],
                    xtol=1e-8,
                )
            )
            assert abs(swing_case(speed, root, refinement=2)["swing_ratio"] - 1) < 1e-6
            crossings.append(root)
        sections.append(dict(speed_over_cs=speed, unity_crossings_y_over_L=crossings))
    ypk = float(brentq(lambda y: swing_case(0.6, y, refinement=2)["peak_ratio"] - 1, 0.1, 1))
    ysw = next(x["unity_crossings_y_over_L"][0] for x in sections if x["speed_over_cs"] == 0.6)
    examples = [
        dict(speed_over_cs=v, y_over_L=y, **swing_case(v, y, refinement=2))
        for v, y in [(0.6, 0.05), (0.6, 0.5), (0.6, 1), (0.9, 0.05), (0.9, 0.1)]
    ]
    summary = dict(
        parameters={**physical_parameters(), "cp_over_cs": float(np.sqrt(3))},
        definition="Full signed velocity range in FP divided by that in FN; zero far-time limits included.",
        verification=dict(
            max_relative_difference_from_cached_peak_map=peak_error,
            doubled_time_resolution_and_extent=checks,
            independent_kernel_checks=kernel_checks,
        ),
        unity_crossings=sections,
        v06=dict(
            peak_boundary_y_over_L=ypk,
            swing_boundary_y_over_L=ysw,
            relative_extent_reduction=1 - ysw / ypk,
        ),
        examples=examples,
        minimum_swing_ratio=float(ratios.min()),
        maximum_swing_ratio=float(ratios.max()),
    )
    np.savez_compressed(
        DATA,
        speed_over_cs=speeds,
        y_over_L=heights,
        swing_ratio_fp_over_fn=ratios,
        peak_ratio_fp_over_fn=peaks,
        minima=minima,
        maxima=maxima,
    )
    REPORT.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(v06=summary["v06"], unity_crossings=sections), indent=2), flush=True)


if __name__ == "__main__":
    DATA.parent.mkdir(parents=True, exist_ok=True)
    compute()
