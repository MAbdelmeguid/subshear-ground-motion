"""Figure 3. Regularized Yoffe pulses, dimensional and scaled peak ratios,
and duration dependence of the unity crossing at fixed smoothing time.
"""

import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

import pulse_family_boundaries as family
from regularized_yoffe_example import slip_rate
from yoffe_boundary_scaling import acceleration_time, direct_velocity
from figure_parameters import T_SECONDS, TAU_S_SECONDS, ACCELERATION_FACTOR

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "yoffe_pulse_distance_profiles.json"
BOUNDARIES = ROOT / "results" / "yoffe_boundary_scaling.json"
CASES = np.array([TAU_S_SECONDS, 2 * TAU_S_SECONDS, T_SECONDS / 6])
COLORS = ["#2d70b7", "#e36321", "#36875c"]
CS_METRES_PER_SECOND = 3500.0
RAW_LIMITS_KM = (0.01, 100.0)
SCALED_LIMITS = (0.01, 30.0)


def compute():
    saved = json.loads(BOUNDARIES.read_text())
    speed = saved["parameters"]["speed_over_cs"]
    vT_km = speed * CS_METRES_PER_SECOND * T_SECONDS / 1000
    cases = []
    checks = []
    for tau_s in CASES:
        h = float(tau_s / T_SECONDS)
        matched = [
            row for row in saved["boundary"] if np.isclose(row["tau_s_over_T"], h, rtol=1e-12, atol=0)
        ]
        if len(matched) != 1:
            raise ValueError(f"The stored boundary sweep must include tau_s/T={h}.")
        crossing = matched[0]["y_star_over_vT"]
        scale = ACCELERATION_FACTOR * h
        lo = min(RAW_LIMITS_KM[0] / vT_km, SCALED_LIMITS[0] * scale)
        hi = max(RAW_LIMITS_KM[1] / vT_km, SCALED_LIMITS[1] * scale)
        distances = np.unique(np.r_[np.geomspace(lo, hi, 361), crossing])
        values = [
            family.peak_values(float(y), speed, "yoffe", samples=401, tau_s_over_T=h) for y in distances
        ]
        ratios = np.array([row["ratio"] for row in values])
        q = np.unique(np.r_[np.linspace(0, 1, 2401), h, 2 * h, 1 - 2 * h, 1 - h, acceleration_time(h)])
        rate = slip_rate(q, duration=1, tau_s=h)
        area = quad(
            lambda z: float(slip_rate(z, duration=1, tau_s=h)),
            0,
            1,
            points=sorted(set([h, 2 * h, 1 - 2 * h, 1 - h])),
            epsabs=1e-11,
        )[0]
        assert abs(area - 1) < 1e-9
        crossing_check = family.peak_values(crossing, speed, "yoffe", samples=2401, tau_s_over_T=h)
        assert abs(crossing_check["ratio"] - 1) < 2e-7
        case_checks = []
        for index in np.unique(np.linspace(0, len(distances) - 1, 7).astype(int)):
            eta = float(distances[index])
            refined = family.peak_values(eta, speed, "yoffe", samples=1601, tau_s_over_T=h)
            relative = abs(refined["ratio"] / ratios[index] - 1)
            assert relative < 2e-7
            independent = [
                abs(direct_velocity(x, eta, speed, h)[j]) for j, x in enumerate(refined["locations"])
            ]
            kernel_error = float(np.max(abs(np.array(independent) / refined["peaks"] - 1)))
            assert kernel_error < 2e-7
            case_checks.append(
                {
                    "y_over_vT": eta,
                    "peak_search_relative_change": relative,
                    "kernel_relative_error": kernel_error,
                }
            )
        cases.append(
            {
                "tau_s_seconds": float(tau_s),
                "tau_R_seconds": float(T_SECONDS - 2 * tau_s),
                "tau_s_over_T": h,
                "L_over_vT": scale,
                "T_acc_seconds": T_SECONDS * acceleration_time(h),
                "y_star_over_vT": crossing,
                "y_star_over_L": crossing / scale,
                "theta_over_T": q.tolist(),
                "slip_rate_T_over_D": rate.tolist(),
                "y_over_vT": distances.tolist(),
                "y_over_L": (distances / scale).tolist(),
                "peak_ratio": ratios.tolist(),
            }
        )
        checks.append(
            {
                "tau_s_seconds": float(tau_s),
                "pulse_area": area,
                "unity_residual": abs(crossing_check["ratio"] - 1),
                "distance_checks": case_checks,
            }
        )
        print(f"tau_s={tau_s:g} s: y*/(vT)={crossing:.6f}, y*/L={crossing / scale:.6f}", flush=True)
    result = {
        "parameters": {
            "T_seconds": T_SECONDS,
            "speed_over_cs": speed,
            "cp_over_cs": float(np.sqrt(3)),
            "tau_s_seconds": CASES.tolist(),
            "length_definition": "Each pulse uses its own L=1.3*v*tau_s.",
            "raw_axis_limits": RAW_LIMITS_KM,
            "scaled_axis_limits": SCALED_LIMITS,
            "raw_distance_unit": "km",
            "vT_km": vT_km,
            "cs_m_per_s": CS_METRES_PER_SECOND,
            "v_m_per_s": speed * CS_METRES_PER_SECOND,
        },
        "cases": cases,
        "verification": checks,
    }
    DATA.write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    DATA.parent.mkdir(parents=True, exist_ok=True)
    compute()
