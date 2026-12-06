"""Steady linear distance-weakening pulse used as the Section 11 reference.

R=1, pulse length ell_p=20 by default; ell_p is NOT the manuscript's L.
The stress is max(1+xi/R,0) in -ell_p<xi<0, and slip rate is zero outside.
Equation (46) of fp_fn_derivation.pdf gives V/kappa = sum a_n sin(n theta).
Analytic continuation is F(z)=i sum a_n w(z)^n = P*V + i Q*V (apart from
the common kappa, which cancels from every peak ratio). Here
w=t-sqrt(t-1)sqrt(t+1), t=1+2z/ell_p, with the decaying upper-half-plane branch.
The manuscript's steady P/Q kernels then give both off-fault components.

This is a steady pulse with prescribed distance-weakening traction, not
an exact steady counterpart of the growing, slip-weakening FD crack.
Matching v and R does not match prestress or the entire constitutive law.
Primary precedent: Dunham & Archuleta (2005), doi:10.1029/2004GL021793.
"""

from pathlib import Path
import json
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import minimize_scalar, brentq
from analyze_scaled import load, mean_speed, RESULTS

HERE = Path(__file__).resolve().parent


def coefficients(r=0.05, modes=1024):
    theta = np.arccos(1 - 2 * r)
    q = 1 / (2 * r)
    n = np.arange(1, modes + 1)
    # theta*sinc(n theta/pi) is sin(n theta)/n, with its n=0 limit.
    s = lambda k: theta * np.sinc(k * theta / np.pi)
    a = 2 / np.pi * ((1 - q) * s(n) + 0.5 * q * (s(n - 1) + s(n + 1)))
    a0 = ((1 - q) * theta + q * np.sin(theta)) / np.pi
    return a0, np.r_[0.0, a]


def analytic(z, r=0.05, modes=1024):
    t = 1 + 2 * np.asarray(z, dtype=complex) * r
    root = np.sqrt(t - 1) * np.sqrt(t + 1)
    w = 1 / (t + root)
    return 1j * np.polynomial.polynomial.polyval(w, coefficients(r, modes)[1])


def analytic_quadrature(z, r=0.05):
    """Independent stress-integral form of the analytic continuation."""
    t = 1 + 2 * complex(z) * r
    root = np.sqrt(t - 1) * np.sqrt(t + 1)
    theta = np.arccos(1 - 2 * r)
    q = 1 / (2 * r)
    a0 = coefficients(r, 1)[0]
    val = quad_vec(
        lambda phi: (1 - q + q * np.cos(phi)) / (t - np.cos(phi)), 0, theta, epsabs=1e-11, epsrel=1e-11
    )[0]
    return 1j * (root * val / np.pi - a0)


def velocity(x, y, speed, r=0.05, modes=1024):
    ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)
    p = analytic(np.asarray(x) + 1j * ap * y, r, modes)
    s = analytic(np.asarray(x) + 1j * ass * y, r, modes)
    return np.array(
        [
            (2 * p.real - (1 + ass**2) * s.real) / (2 * (1 - ass**2)),
            ((1 + ass**2) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * (1 - ass**2)),
        ]
    )


def peaks(y, speed, r=0.05, modes=1024, samples=1601):
    length = 1 / r
    # Dense grid over the slip zone and near both tips, with wide tails.
    tail = np.geomspace(max(y / 20, 1e-5), max(100 * length, 100 * y), 180)
    near = np.linspace(-max(5, 4 * y), max(5, 4 * y), samples // 2)
    x = np.unique(np.r_[-length - tail, np.linspace(-length, 0, samples), near, near - length, tail])
    f = abs(velocity(x, y, speed, r, modes))
    vals = []
    positions = []
    for k in [0, 1]:
        # Refine every sampled local maximum: peaks can exchange order.
        ids = np.flatnonzero((f[k, 1:-1] >= f[k, :-2]) & (f[k, 1:-1] >= f[k, 2:])) + 1
        candidates = []
        for j in ids:
            if f[k, j] < 0.85 * f[k].max():
                continue
            opt = minimize_scalar(
                lambda u: -abs(velocity(u, y, speed, r, modes)[k]),
                bounds=(x[j - 1], x[j + 1]),
                method="bounded",
                options={"xatol": 1e-10},
            )
            candidates.append((-float(opt.fun), float(opt.x)))
        assert candidates and max(f[k, 0], f[k, -1]) < 0.01 * f[k].max()
        val, pos = max(candidates)
        vals.append(val)
        positions.append(pos)
    return dict(ratio=vals[0] / vals[1], peaks=vals, positions=positions)


def main():
    r = 0.05
    speeds = [mean_speed(load(tag)) for tag in ["scaled15", "scaled20", "scaled30"]]
    ys = np.geomspace(0.028, 2.3, 85)
    cases = []
    for speed in speeds:
        values = [peaks(float(y), speed, r) for y in ys]
        ratios = np.array([v["ratio"] for v in values])
        cross = np.flatnonzero((ratios[:-1] > 1) & (ratios[1:] <= 1))
        boundary = None
        if len(cross):
            j = cross[0]
            boundary = brentq(lambda y: peaks(y, speed, r)["ratio"] - 1, ys[j], ys[j + 1], xtol=1e-8)
        cases.append(
            dict(speed=speed, y_over_R=ys.tolist(), ratio=ratios.tolist(), y_star_over_R=boundary)
        )
        print("steady", speed, "boundary", boundary, flush=True)
    checks = []
    for speed in speeds:
        for y in [0.028, 0.1, 0.5, 2.3]:
            a = peaks(y, speed, r, 1024)
            b = peaks(y, speed, r, 2048, 2401)
            error = abs(a["ratio"] / b["ratio"] - 1)
            assert error < 1e-5, error
            checks.append(dict(speed=speed, y_over_R=y, relative_ratio_change=error))
    integral_checks = []
    for z in [-0.5 + 0.03j, -3 + 0.1j, 0.2 + 0.1j, -15 + 2j]:
        a = analytic(z, r)
        b = analytic_quadrature(z, r)
        err = abs(a - b) / abs(b)
        assert err < 1e-7, (z, err)
        integral_checks.append(dict(z=str(z), relative_error=float(err)))
    report = dict(
        R_over_pulse_length=r,
        traction_mean_fraction=coefficients(r)[0],
        assumptions="Same v and R; distance-weakening steady pulse, not the FD slip-weakening constitutive problem.",
        cases=cases,
        resolution_checks=checks,
        independent_integral_checks=integral_checks,
    )
    (RESULTS / "steady_pulse_reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Steady reference and checks saved.", flush=True)


if __name__ == "__main__":
    main()
