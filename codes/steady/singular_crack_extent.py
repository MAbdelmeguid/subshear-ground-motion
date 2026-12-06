"""Peak-ratio diagnostic for the singular, steady mode-II crack.

Source: Mello, Bhat & Rosakis (2016), JMPS 93, equations (1)-(6),
https://doi.org/10.1016/j.jmps.2016.02.031 .
The crossover and separate peak maximizations are calculated here.
This scale-free crack-tip field is not a finite-source far-field solution.
Run with python.
"""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CP_CS = np.sqrt(3.0)
SPEEDS = (0.2, 0.4, 0.6, 0.9)
COLORS = ("#0072B2", "#009E73", "#D55E00", "#9B59A0")
ZETA = np.unique(
    np.r_[-np.geomspace(10, 1e6, 1500), np.linspace(-10, 10, 10001), np.geomspace(10, 1e6, 1500)]
)


def fields(xi, y, speed):
    """Mello (1)-(5) / shared v*KII/(mu*D*sqrt(2*pi)).

    Use atan2 to retain the correct quadrant behind the crack tip.
    r_j = r*gamma_j, so the denominators below equal sqrt(r*gamma_j).
    """
    ap = np.sqrt(1.0 - (speed / CP_CS) ** 2)
    ass = np.sqrt(1.0 - speed**2)
    rp, rs = np.hypot(xi, ap * y), np.hypot(xi, ass * y)
    tp, ts = np.arctan2(ap * y, xi), np.arctan2(ass * y, xi)
    fp = ass * (2 * np.sin(tp / 2) / np.sqrt(rp) - (1 + ass**2) * np.sin(ts / 2) / np.sqrt(rs))
    fn = -(2 * ap * ass * np.cos(tp / 2) / np.sqrt(rp) - (1 + ass**2) * np.cos(ts / 2) / np.sqrt(rs))
    return fp, fn


def peaks(speed, y=1.0):
    """Search all extrema on an extended grid, then refine each one.

    Optimize in zeta=xi/y for uniform resolution across distances,
    while evaluating the actual fields at the requested y.
    """
    result = []
    grid = fields(ZETA * y, y, speed)
    for i, component in enumerate(grid):
        a = np.abs(component)
        candidates = np.flatnonzero((a[1:-1] > a[:-2]) & (a[1:-1] > a[2:])) + 1
        extrema = [
            minimize_scalar(
                lambda z: -abs(fields(z * y, y, speed)[i]),
                bounds=(ZETA[j - 1], ZETA[j + 1]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            for j in candidates
        ]
        best = min(extrema, key=lambda opt: opt.fun)
        assert -best.fun > max(a[0], a[-1]), "Peak touches search boundary"
        result.append((float(-best.fun), float(best.x * y)))
    return result


def ratio(speed, y=1.0):
    p = peaks(speed, y)
    return p[0][0] / p[1][0]


def crossover_speed():
    """Rupture speed v/c_s where the separate FP and FN peaks coincide."""
    return brentq(lambda b: ratio(b) - 1, 0.2, 0.5, xtol=1e-12)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    distances = np.geomspace(1e-3, 1e3, 81)
    records = []
    for speed in SPEEDS:
        p = np.asarray([peaks(speed, y) for y in distances])
        amp = p[:, :, 0]
        rpk = amp[:, 0] / amp[:, 1]
        expected = np.asarray(peaks(speed))[:, 0]
        # Check the actual evaluated fields, not just the drawn horizontal lines.
        np.testing.assert_allclose(
            amp * np.sqrt(distances[:, None]),
            np.broadcast_to(expected, amp.shape),
            rtol=2e-11,
            atol=1e-13,
        )
        np.testing.assert_allclose(rpk, ratio(speed), rtol=2e-11)
        records.append(
            dict(
                speed=speed,
                ratio=float(rpk[0]),
                y_over_y0=distances.tolist(),
                peak_ratio=rpk.tolist(),
                fp_peak_scaled=amp[:, 0].tolist(),
                fn_peak_scaled=amp[:, 1].tolist(),
            )
        )

    crossover = crossover_speed()
    cr = np.sqrt(2 - 2 / np.sqrt(3))
    velocities = np.unique(np.r_[np.linspace(0.02, cr - 0.002, 220), SPEEDS, crossover])
    curve = np.asarray([ratio(b) for b in velocities])
    report = dict(
        model="Singular steady mode-II crack; Mello et al. (2016), equations 1-6",
        source="https://doi.org/10.1016/j.jmps.2016.02.031",
        cp_over_cs=float(CP_CS),
        crossover_v_over_cs=float(crossover),
        distance_reference="y0 is arbitrary; no intrinsic outer length scale",
        scope="Formal singular field only; not the far field of a finite rupture",
        peak_scaling="Each component maximum scales as y**(-1/2)",
        amplitude_normalization="Fields divided by v*KII/(mu*D*sqrt(2*pi)); y0=1",
        cases=records,
        speed_sweep=velocities.tolist(),
        ratio_sweep=curve.tolist(),
    )
    (OUT / "singular_crack_extent.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                crossover=crossover,
                cases=[{k: d[k] for k in ("speed", "ratio")} for d in records],
                checked_distance_range=[distances[0], distances[-1]],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
