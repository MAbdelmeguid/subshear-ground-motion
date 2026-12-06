"""Figure 2: baseline Yoffe map and pulse-family boundaries.

Run with --plot-only to reuse checked data. Both panels use the reference
length 1.3*v*tau_s; parameters are shared through figure_parameters.py.
"""

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad

import pulse_family_boundaries as family
import regularized_yoffe_example as model
from figure_parameters import T_SECONDS, TAU_S_SECONDS

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results" / "regularized_yoffe_smoothing_comparison.npz"
REPORT = DATA.with_name("regularized_yoffe_smoothing_comparison_results.json")
TAU_S = np.array([TAU_S_SECONDS])
DURATIONS = np.array([T_SECONDS])
TAU_R = DURATIONS - 2 * TAU_S
DISTANCES = np.geomspace(0.0012, 40, 121)
SPEEDS = np.r_[np.linspace(0.1, 0.98, 89), 0.99, 0.995, 0.999]


def column(args):
    panel, speed = args
    h = TAU_S[panel] / DURATIONS[panel]
    values = [
        family.peak_values(distance * h, speed, "yoffe", samples=201, tau_s_over_T=h)["ratio"]
        for distance in DISTANCES
    ]
    return panel, speed, values


def direct_velocity(x, eta, speed, h):
    """Independent adaptive integration of the real Poisson kernels."""
    ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)
    breaks = [0, h, 2 * h, 1 - 2 * h, 1 - h, 1]

    def integral(a, conjugate):
        points = sorted(set(breaks + [float(np.clip(q, 0, 1)) for q in [-x - a, -x, -x + a]]))

        def integrand(q):
            numerator = x + q if conjugate else a
            return float(model.slip_rate(q, tau_s=h)) * numerator / (np.pi * ((x + q) ** 2 + a * a))

        return quad(integrand, 0, 1, points=points, epsabs=2e-10, epsrel=2e-10, limit=500)[0]

    pp, ps = integral(ap * eta, False), integral(ass * eta, False)
    qp, qs = integral(ap * eta, True), integral(ass * eta, True)
    return np.array(
        [
            (2 * pp - (1 + ass * ass) * ps) / (2 * speed * speed),
            ((1 + ass * ass) * qs - 2 * ap * ass * qp) / (2 * ass * speed * speed),
        ]
    )


def compute():
    ratios = np.zeros((len(TAU_S), len(DISTANCES), len(SPEEDS) + 1))
    jobs = [(i, float(speed)) for i in range(len(TAU_S)) for speed in SPEEDS]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for count, (i, speed, values) in enumerate(pool.map(column, jobs), 1):
            j = int(np.argmin(abs(SPEEDS - speed)))
            ratios[i, :, j] = values
            if count % 16 == 0:
                print(f"Computed {count}/{len(jobs)} speed columns", flush=True)
    checks = []
    for panel, h in enumerate(TAU_S / DURATIONS):
        for speed in [0.1, 0.6, 0.9, 0.999]:
            for distance in [0.0012, 0.6, 40]:
                eta = distance * h
                coarse = family.peak_values(eta, speed, "yoffe", samples=201, tau_s_over_T=h)
                fine = family.peak_values(eta, speed, "yoffe", samples=1601, tau_s_over_T=h)
                entry = {
                    "panel": panel,
                    "speed_over_cs": speed,
                    "y_over_v_tau_s": distance,
                    "ratio": fine["ratio"],
                    "peak_search_relative_change": abs(coarse["ratio"] / fine["ratio"] - 1),
                }
                if speed in [0.6, 0.999]:
                    peaks = [
                        abs(direct_velocity(x, eta, speed, h)[component])
                        for component, x in enumerate(fine["locations"])
                    ]
                    entry["kernel_quadrature_relative_error"] = float(
                        np.max(abs(np.array(peaks) / fine["peaks"] - 1))
                    )
                checks.append(entry)
    peak_error = max(row["peak_search_relative_change"] for row in checks)
    kernel_error = max(row.get("kernel_quadrature_relative_error", 0) for row in checks)
    assert peak_error < 2e-5, peak_error
    assert kernel_error < 2e-5, kernel_error
    np.savez_compressed(
        DATA,
        speed_over_cs=np.r_[SPEEDS, 1.0],
        y_over_v_tau_s=DISTANCES,
        tau_R_seconds=TAU_R,
        tau_s_seconds=TAU_S,
        durations_seconds=DURATIONS,
        peak_ratio_fp_over_fn=ratios,
    )
    REPORT.write_text(
        json.dumps(
            {
                "parameters": {
                    "tau_R_seconds": TAU_R.tolist(),
                    "tau_s_seconds": TAU_S.tolist(),
                    "durations_seconds": DURATIONS.tolist(),
                    "normalization": "Cached distances: y/(v*tau_s). Both plotted panels: y/(1.3*v*tau_s), baseline tau_s=0.4 s for all families.",
                    "cs_endpoint": "Analytical ratio limit zero; velocity field not evaluated at c_s.",
                },
                "verification": {
                    "max_peak_search_relative_change": peak_error,
                    "max_kernel_quadrature_relative_error": kernel_error,
                    "benchmarks": checks,
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Verified maps: peak search {peak_error:.2e}, independent kernels {kernel_error:.2e}",
        flush=True,
    )


if __name__ == "__main__":
    DATA.parent.mkdir(parents=True, exist_ok=True)
    compute()
