"""Separate-peak FP/FN equality boundaries for finite slip pulses.

Pulse families discussed by Tinti et al. (2005), doi:10.1785/0120040177.
The smoothed truncated-Kostrov example applies the same triangular smoothing
as the regularized Yoffe, using the current manuscript's pulse-shape ratios.
These are our calculated boundaries, not curves taken from that paper.
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

import regularized_yoffe_example as yoffe
from figure_parameters import TAU_S_OVER_T, TAU_R_OVER_T, physical_parameters

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "pulse_family_boundaries.json"
FAMILIES = ("yoffe", "triangle", "kostrov", "boxcar")
LABELS = {
    "yoffe": "Regularized Yoffe",
    "triangle": "Triangular",
    "kostrov": "Smoothed Kostrov",
    "boxcar": "Boxcar",
}
COLORS = {"yoffe": "#2d70b7", "triangle": "#e36321", "kostrov": "#36875c", "boxcar": "#8a5da8"}
SMOOTHING, BASE_DURATION = TAU_S_OVER_T, TAU_R_OVER_T


def profile(q, family):
    """r(q)=T Delta v_x/D, q=theta/T; all four have unit area on [0,1]."""
    q = np.asarray(q)
    if family == "boxcar":
        return np.where((q > 0) & (q < 1), 1.0, 0.0)
    if family == "triangle":
        return 2 * np.maximum(1 - abs(2 * q - 1), 0.0)
    if family == "yoffe":
        return yoffe.slip_rate(q)
    h, r = SMOOTHING, BASE_DURATION

    def moments(t):
        s = np.clip(t / r, 0, 1)
        return np.sqrt(s), r / 3 * s**1.5

    f0, m0 = moments(q)
    f1, m1 = moments(q - h)
    f2, m2 = moments(q - 2 * h)
    result = (q * (f0 - f1) - (m0 - m1) + (2 * h - q) * (f1 - f2) + (m1 - m2)) / h**2
    return np.where((q > 0) & (q < 1), np.maximum(result, 0.0), 0.0)


def cauchy(z, family, *, tau_s_over_T=SMOOTHING):
    """Open-domain transform C(z)=i/pi int_0^1 r(q)/(z+q) dq, Im(z)>0.

    Re C and Im C are the Poisson and conjugate-Poisson convolutions.
    For smoothed singular pulses the exact second primitive of the base
    transform gives the triangular convolution as a second divided difference.
    """
    z = np.asarray(z, dtype=complex)
    if family == "boxcar":
        return 1j / np.pi * np.log1p(1 / z)
    if family == "triangle":
        return 4j / np.pi * (-z * np.log1p(0.5 / z) + (1 + z) * np.log1p(0.5 / (z + 0.5)))
    h, r = tau_s_over_T, 1 - 2 * tau_s_over_T

    def primitive(w):
        if family == "yoffe":
            s = np.sqrt(w) * np.sqrt(w + r)
            a = np.arcsinh(np.sqrt(w / r))
            return 2j / (np.pi * r) * ((w / 2 - r / 4) * s + (r * w + r * r / 4) * a - w * w / 2)
        return (
            1j
            / np.pi
            * (
                4 / 3 * w * np.sqrt(w / r) * np.arctan(np.sqrt(r / w))
                + (w + r / 3) * np.log(w + r)
                - w / 3
            )
        )

    return (primitive(z + 2 * h) - 2 * primitive(z + h) + primitive(z)) / h**2


def velocity(x, eta, speed, family, *, tau_s_over_T=SMOOTHING):
    """x=xi/L, eta=y/L; output is T v_i/D."""
    ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)
    p = cauchy(np.asarray(x) + 1j * ap * eta, family, tau_s_over_T=tau_s_over_T)
    s = cauchy(np.asarray(x) + 1j * ass * eta, family, tau_s_over_T=tau_s_over_T)
    return np.array(
        [
            (2 * p.real - (1 + ass * ass) * s.real) / (2 * speed * speed),
            ((1 + ass * ass) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * speed * speed),
        ]
    )


def peak_values(eta, speed, family, samples=301, *, tau_s_over_T=SMOOTHING):
    """Search both signs and all extrema, including near source breakpoints."""
    extent = max(4.0, 8 * eta)
    offsets = np.geomspace(max(eta * 0.02, 1e-10), max(0.1, 2 * eta), 20)
    h, r = tau_s_over_T, 1 - 2 * tau_s_over_T
    breaks = [0.0, 0.5, 1.0] if family == "triangle" else [0.0, h, 2 * h, r, r + h, 1.0]
    grid = np.unique(
        np.r_[
            np.linspace(-1 - extent, extent, samples),
            np.linspace(-1, 0, samples),
            np.concatenate([-b + np.r_[-offsets, 0.0, offsets] for b in breaks]),
        ]
    )
    # Merge nearly identical nodes contributed by different grid segments.
    # Otherwise a peak can get a zero-width numerical refinement bracket.
    grid = np.unique(np.round(grid, 12))
    values = abs(velocity(grid, eta, speed, family, tau_s_over_T=tau_s_over_T))
    peaks, locations = [], []
    for component in range(2):
        ids = np.unique(
            np.r_[
                np.argmax(values[component]),
                np.flatnonzero(
                    (values[component, 1:-1] > values[component, :-2])
                    & (values[component, 1:-1] > values[component, 2:])
                )
                + 1,
            ]
        )
        candidates = []
        for i in ids:
            if 0 < i < len(grid) - 1:
                # Ignore roundoff extrema far below the dominant peak.
                if values[component, i] < 0.2 * np.max(values[component]):
                    continue
                result = minimize_scalar(
                    lambda x: (
                        -abs(velocity(x, eta, speed, family, tau_s_over_T=tau_s_over_T)[component])
                    ),
                    bounds=(grid[i - 1], grid[i + 1]),
                    method="bounded",
                    options={"xatol": 1e-12},
                )
                candidates.append((-result.fun, result.x))
        amplitude, location = max(candidates)
        assert max(values[component, 0], values[component, -1]) < amplitude
        peaks.append(float(amplitude))
        locations.append(float(location))
    return {"ratio": peaks[0] / peaks[1], "peaks": peaks, "locations": locations}


def verify_transforms():
    errors = {}
    for family in FAMILIES:
        errors[family] = []
        area = quad(
            lambda q: float(profile(q, family)),
            0,
            1,
            points=[SMOOTHING, 2 * SMOOTHING, 0.5, BASE_DURATION, BASE_DURATION + SMOOTHING],
            epsabs=1e-11,
        )[0]
        assert abs(area - 1) < 1e-9, (family, area)
        for z in [-0.98 + 0.002j, -0.5 + 0.07j, -0.08 + 0.01j, 0.3 + 0.4j, -2 + 0.2j]:

            def f(q):
                return 1j / np.pi * float(profile(q, family)) / (z + q)

            direct = sum(
                quad(
                    lambda q: part(f(q)),
                    0,
                    1,
                    points=[
                        SMOOTHING,
                        2 * SMOOTHING,
                        0.5,
                        BASE_DURATION,
                        BASE_DURATION + SMOOTHING,
                        float(np.clip(-z.real, 0, 1)),
                    ],
                    epsabs=2e-11,
                    epsrel=2e-11,
                    limit=300,
                )[0]
                * factor
                for part, factor in [(np.real, 1), (np.imag, 1j)]
            )
            error = abs(cauchy(z, family) - direct)
            errors[family].append(float(error))
            assert error < 2e-9, (family, z, cauchy(z, family), direct)
    return errors


def compute():
    verification = {"cauchy_quadrature_absolute_errors": verify_transforms()}
    curves, benchmarks = {}, []
    vmin, vmax, emin, emax = 0.1, 0.999, 1e-5, 1.0
    for family in FAMILIES:

        def residual(speed, eta):
            return peak_values(eta, speed, family)["ratio"] - 1

        trial_eta = np.geomspace(emin, emax, 101)
        low_values = np.array([residual(vmin, eta) for eta in trial_eta])
        crossings = [
            brentq(lambda eta: residual(vmin, eta), trial_eta[i], trial_eta[i + 1], xtol=1e-11)
            for i in range(len(trial_eta) - 1)
            if low_values[i] * low_values[i + 1] < 0
        ]
        divisions = [emin] + crossings + [emax]
        branches = []
        for low, high in zip(divisions[:-1], divisions[1:]):
            if residual(vmin, np.sqrt(low * high)) <= 0:
                continue
            count = max(40, int(210 * np.log(high / low) / np.log(emax / emin)))
            distances = np.geomspace(low, high, count)
            speeds = []
            for eta in distances:
                f_low = residual(vmin, eta)
                if abs(f_low) < 1e-7:
                    speed = vmin
                else:
                    assert residual(vmax, eta) < 0
                    speed = brentq(lambda v: residual(v, eta), vmin, vmax, xtol=2e-9)
                speeds.append(float(speed))
            branches.append({"speed_over_cs": speeds, "y_over_L": distances.tolist()})
        curves[family] = branches
        for eta in [0.001, 0.01, 0.05, 0.1, 0.3, 0.6]:
            # Audit for extra unity crossings rather than assume one per eta.
            trial_v = np.linspace(vmin, 0.999, 25)
            signs = np.array([residual(v, eta) for v in trial_v])
            assert np.count_nonzero(signs[:-1] * signs[1:] < 0) <= 1
        for branch in branches:
            for i in np.linspace(0, len(branch["speed_over_cs"]) - 1, 7).astype(int):
                speed, eta = branch["speed_over_cs"][i], branch["y_over_L"][i]
                refined = peak_values(eta, speed, family, samples=1601)
                benchmarks.append(
                    {
                        "family": family,
                        "speed_over_cs": speed,
                        "y_over_L": eta,
                        "refined_peak_ratio": refined["ratio"],
                        "unity_residual": abs(refined["ratio"] - 1),
                    }
                )
        print(
            f"Computed {LABELS[family]}: {sum(len(b['speed_over_cs']) for b in branches)} points",
            flush=True,
        )
    verification["refined_peak_search"] = benchmarks
    verification["max_refined_unity_residual"] = max(b["unity_residual"] for b in benchmarks)
    assert verification["max_refined_unity_residual"] < 2e-6
    # Independent prior regularized-Yoffe implementation at the original example.
    old = yoffe.peak_values(0.05, 0.6, 512, extent=16, samples=12001)["peak_ratio_fp_over_fn"]
    new = peak_values(0.05, 0.6, "yoffe")["ratio"]
    verification["prior_yoffe_example_relative_error"] = abs(old / new - 1)
    assert abs(old / new - 1) < 1e-7
    payload = {
        "parameters": {
            **physical_parameters(),
            "cp_over_cs": float(np.sqrt(3)),
            "tau_s_over_T": SMOOTHING,
            "underlying_duration_over_T": BASE_DURATION,
            "speed_limits": [vmin, vmax],
            "distance_limits": [emin, emax],
            "normalization": "All pulses have equal D and support duration T; L=vT.",
        },
        "curves": curves,
        "verification": verification,
    }
    DATA.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"Boundary verification: max |R_pk-1|={verification['max_refined_unity_residual']:.3e}",
        flush=True,
    )


if __name__ == "__main__":
    DATA.parent.mkdir(parents=True, exist_ok=True)
    compute()
