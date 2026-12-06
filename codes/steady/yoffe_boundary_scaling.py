"""Outer FP/FN equality distance versus time to peak slip rate, T_acc.

T=15 s and c_p/c_s=sqrt(3) are fixed; tau_R=T-2*tau_s.
The fixed distance scale v*T separates boundary motion from normalization.
T_acc is computed from the pulse maximum; Tinti et al. (2005), equation (6),
give T_acc approximately 1.3*tau_s. The approximation is not imposed on the
broad smoothing range explored here. As tau_s/T -> 0, T_acc/tau_s -> 4/3.
The small-tau_s reference uses the smoothed inverse-square-root front:
C(z) = (4i/3)[(z+2)^(3/2)-2(z+1)^(3/2)+z^(3/2)], Im z>0,
with coordinates divided by v*tau_s. A common amplitude cancels in the ratio.
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

import pulse_family_boundaries as family
from regularized_yoffe_example import yoffe_moments, slip_rate
from figure_parameters import T_SECONDS, TAU_S_SECONDS, TAU_S_OVER_T

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "yoffe_boundary_scaling.json"


def acceleration_time(h):
    """Exact T_acc/T: zero of the smoothed pulse derivative on (h,2h)."""
    if not 0 < h < 0.5:
        raise ValueError("Require 0 < tau_s/T < 1/2.")
    r = 1 - 2 * h
    # The derivative is proportional to F(q)-2F(q-h)+F(q-2h),
    # where F is the unit-area Yoffe CDF and the last term vanishes here.
    return brentq(
        lambda q: yoffe_moments(q, r)[0] - 2 * yoffe_moments(q - h, r)[0], h, 2 * h, xtol=1e-15
    )


def add_acceleration_times(saved):
    saved["parameters"]["T_seconds"] = T_SECONDS
    saved["parameters"]["marked_tau_s_seconds"] = [TAU_S_SECONDS, 2 * TAU_S_SECONDS]
    for h in [TAU_S_OVER_T, 2 * TAU_S_OVER_T]:
        if not any(np.isclose(row["tau_s_over_T"], h, rtol=1e-12, atol=0) for row in saved["boundary"]):
            eta = boundary(h, saved["parameters"]["speed_over_cs"])
            saved["boundary"].append(
                {
                    "tau_s_over_T": h,
                    "tau_R_over_T": 1 - 2 * h,
                    "y_star_over_vT": eta,
                    "y_star_over_v_tau_s": None if eta is None else eta / h,
                }
            )
            fine = family.peak_values(
                eta, saved["parameters"]["speed_over_cs"], "yoffe", samples=2401, tau_s_over_T=h
            )
            assert abs(fine["ratio"] - 1) < 2e-5
    saved["boundary"].sort(key=lambda row: row["tau_s_over_T"])
    for row in saved["boundary"]:
        h = row["tau_s_over_T"]
        acc = acceleration_time(h)
        row["T_acc_over_T"] = acc
        row["T_acc_over_tau_s"] = acc / h
        row["y_star_over_vT_acc"] = (
            None if row["y_star_over_vT"] is None else row["y_star_over_vT"] / acc
        )
    coefficient = saved["small_smoothing_coefficient"]
    saved["small_acceleration_time_coefficient"] = None if coefficient is None else coefficient * 3 / 4
    saved["parameters"]["T_acc_definition"] = (
        "Time to maximum slip rate, calculated from the exact pulse derivative."
    )
    saved["parameters"]["T_acc_reference"] = (
        "Tinti et al. (2005), equation (6): T_acc approximately 1.3*tau_s; doi:10.1785/0120040177."
    )
    checks = []
    for h in [1e-4, 0.001, 0.01, 1 / 12, 1 / 6, 0.3, 0.49]:
        acc = acceleration_time(h)
        numerical = minimize_scalar(
            lambda q: -float(slip_rate(q, tau_s=h)),
            bounds=(h, 2 * h),
            method="bounded",
            options={"xatol": 1e-14},
        ).x
        error = abs(acc - numerical) / acc
        assert error < 2e-7, error
        checks.append({"tau_s_over_T": h, "T_acc_over_T": acc, "relative_peak_time_error": error})
    saved["verification"]["acceleration_time_checks"] = checks
    return saved


def direct_velocity(x, eta, speed, h):
    """Adaptive smoothing quadrature, avoiding small-h moment subtraction."""
    ap, ass = np.sqrt(1 - speed * speed / 3), np.sqrt(1 - speed * speed)
    r = 1 - 2 * h

    def convolve(a):
        def integrand(s):
            z = x + h * s + 1j * a
            q = r / z
            base = 2j / (np.pi * r) * q / (np.sqrt(1 + q) + 1)
            return (1 - abs(s - 1)) * base

        points = [1, float(np.clip(-x / h, 0, 2))]
        return sum(
            factor
            * quad(
                lambda s: part(integrand(s)), 0, 2, points=points, epsabs=2e-10, epsrel=2e-10, limit=300
            )[0]
            for part, factor in [(np.real, 1), (np.imag, 1j)]
        )

    p, s = convolve(ap * eta), convolve(ass * eta)
    return np.array(
        [
            (2 * p.real - (1 + ass * ass) * s.real) / (2 * speed * speed),
            ((1 + ass * ass) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * speed * speed),
        ]
    )


def boundary(h, speed, samples=401):
    def residual(eta):
        return family.peak_values(eta, speed, "yoffe", samples=samples, tau_s_over_T=h)["ratio"] - 1

    distances = np.geomspace(max(1e-8, h * 1e-3), 2, 55)
    values = np.array([residual(eta) for eta in distances])
    roots = [
        brentq(residual, distances[i], distances[i + 1], xtol=1e-12, rtol=1e-10)
        for i in range(len(distances) - 1)
        if values[i] > 0 and values[i + 1] < 0
    ]
    assert values[-1] < 0, "Enlarge the outer distance search."
    return max(roots) if roots else None


def front_ratio(distance, speed, samples=1001):
    ap, ass = np.sqrt(1 - speed * speed / 3), np.sqrt(1 - speed * speed)

    def cauchy(z):
        return 4j / 3 * ((z + 2) ** 1.5 - 2 * (z + 1) ** 1.5 + z**1.5)

    def velocity(x):
        p, s = cauchy(x + 1j * ap * distance), cauchy(x + 1j * ass * distance)
        return np.array(
            [
                (2 * p.real - (1 + ass * ass) * s.real) / (2 * speed * speed),
                ((1 + ass * ass) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * speed * speed),
            ]
        )

    x = np.unique(
        np.round(
            np.r_[
                np.linspace(-20, 10, samples),
                np.linspace(-3, 1, samples),
                -np.geomspace(20, 1000, 120),
                np.geomspace(10, 1000, 120),
            ],
            12,
        )
    )
    values = abs(velocity(x))
    peaks = []
    for j in range(2):
        ids = np.unique(
            np.r_[
                np.argmax(values[j]),
                np.flatnonzero((values[j, 1:-1] > values[j, :-2]) & (values[j, 1:-1] > values[j, 2:]))
                + 1,
            ]
        )
        candidates = [
            -minimize_scalar(
                lambda z: -abs(velocity(z)[j]),
                bounds=(x[i - 1], x[i + 1]),
                method="bounded",
                options={"xatol": 1e-12},
            ).fun
            for i in ids
            if 0 < i < len(x) - 1 and values[j, i] > 0.2 * max(values[j])
        ]
        peaks.append(max(candidates))
        assert max(values[j, 0], values[j, -1]) < peaks[-1]
    return peaks[0] / peaks[1]


def compute(speed=0.6):
    h_values = np.unique(
        np.r_[
            np.geomspace(1e-4, 0.03, 75),
            np.linspace(0.03, 0.49, 100),
            TAU_S_OVER_T,
            2 * TAU_S_OVER_T,
            1 / 12,
            1 / 6,
        ]
    )
    rows = []
    for i, h in enumerate(h_values):
        eta = boundary(float(h), speed)
        rows.append(
            {
                "tau_s_over_T": float(h),
                "tau_R_over_T": float(1 - 2 * h),
                "y_star_over_vT": eta,
                "y_star_over_v_tau_s": None if eta is None else eta / h,
            }
        )
        if (i + 1) % 25 == 0:
            print(f"Computed {i + 1}/{len(h_values)} smoothing values", flush=True)
    coefficient = None
    if front_ratio(0.001, speed) > 1:
        coefficient = brentq(lambda y: front_ratio(y, speed) - 1, 0.001, 3, xtol=1e-11)
        assert abs(front_ratio(coefficient, speed, samples=4001) - 1) < 1e-7
    checks = []
    selected = np.unique(
        np.r_[
            np.linspace(0, len(rows) - 1, 11).astype(int),
            np.argmin(abs(h_values - 1 / 12)),
            np.argmin(abs(h_values - 1 / 6)),
        ]
    )
    for index in selected:
        row = rows[index]
        h = row["tau_s_over_T"]
        eta = row["y_star_over_vT"]
        if eta is None:
            continue
        fine = family.peak_values(eta, speed, "yoffe", samples=2401, tau_s_over_T=h)
        direct = [abs(direct_velocity(x, eta, speed, h)[j]) for j, x in enumerate(fine["locations"])]
        checks.append(
            {
                "tau_s_over_T": h,
                "unity_residual": abs(fine["ratio"] - 1),
                "independent_kernel_relative_error": float(
                    np.max(abs(np.array(direct) / fine["peaks"] - 1))
                ),
            }
        )
    assert max(row["unity_residual"] for row in checks) < 2e-5
    assert max(row["independent_kernel_relative_error"] for row in checks) < 2e-5
    extra = []
    if coefficient is not None:
        for h in [1e-5, 3e-5, 1e-4]:
            eta = boundary(h, speed, samples=801)
            extra.append(
                {
                    "tau_s_over_T": h,
                    "coefficient": eta / h,
                    "relative_difference_from_limit": abs(eta / h / coefficient - 1),
                }
            )
    result = {
        "parameters": {
            "speed_over_cs": speed,
            "T_seconds": T_SECONDS,
            "cp_over_cs": float(np.sqrt(3)),
            "normalization": "Fixed v*T, with tau_R=T-2*tau_s.",
        },
        "boundary": rows,
        "small_smoothing_coefficient": coefficient,
        "verification": {"boundary_checks": checks, "small_smoothing_convergence": extra},
    }
    DATA.write_text(json.dumps(add_acceleration_times(result), indent=2) + "\n")
    print("Small-smoothing coefficient:", coefficient, flush=True)
    for row in rows:
        if row["tau_s_over_T"] in [1 / 12, 1 / 6]:
            print(row, flush=True)


if __name__ == "__main__":
    DATA.parent.mkdir(parents=True, exist_ok=True)
    compute()
