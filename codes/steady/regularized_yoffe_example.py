"""Steady regularized Yoffe solution (Tinti et al., doi:10.1785/0120040177)."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre
from figure_parameters import TAU_S_OVER_T, TAU_R_OVER_T

ROOT = Path(__file__).resolve().parent
D, T, TAU_S, TAU_R = 1.0, 1.0, TAU_S_OVER_T, TAU_R_OVER_T
BREAKS = np.unique([0, TAU_S, 2 * TAU_S, TAU_R, TAU_R + TAU_S, T])


def yoffe_moments(t, tau_r=TAU_R):
    """Zeroth and first incomplete moments of the unit-area singular Yoffe."""
    r = np.clip(np.asarray(t) / tau_r, 0, 1)
    angle = np.arcsin(np.sqrt(r))
    root = np.sqrt(r * (1 - r))
    mass = 2 / np.pi * (angle + root)
    moment = tau_r / (2 * np.pi) * (angle - root * (1 - 2 * r))
    return mass, moment


def slip_rate(theta, *, duration=T, tau_s=TAU_S):
    """Exact triangular convolution expressed through incomplete moments."""
    tau_r = duration - 2 * tau_s
    if tau_s <= 0 or tau_r <= 0:
        raise ValueError("Require 0 < 2*tau_s < duration.")
    theta = np.asarray(theta)
    f0, m0 = yoffe_moments(theta, tau_r)
    f1, m1 = yoffe_moments(theta - tau_s, tau_r)
    f2, m2 = yoffe_moments(theta - 2 * tau_s, tau_r)
    value = D / tau_s**2 * (theta * (f0 - f1) - (m0 - m1) + (2 * tau_s - theta) * (f1 - f2) + (m1 - m2))
    assert np.min(value) > -1e-10, "Unexpected negative slip rate"
    return np.where((theta > 0) & (theta < duration), np.maximum(value, 0), 0.0)


@lru_cache(maxsize=None)
def smoothing_rule(n, tau_s=TAU_S):
    nodes, weights = roots_legendre(n)
    u = np.concatenate([tau_s * (nodes + 1) / 2, tau_s + tau_s * (nodes + 1) / 2])
    g = np.maximum(0, 1 - np.abs(u - tau_s) / tau_s) / tau_s
    return u, np.tile(weights * tau_s / 2, 2) * g


def velocity(xi, y, speed=0.6, n=128, *, duration=T, tau_s=TAU_S):
    """Kernel convolutions via an independently integrable Cauchy transform.

    For the unsmoothed spatial pulse, its Cauchy transform is
    2i D/(pi tau_R) [sqrt(1+v tau_R/z)-1], Im(z)>0.
    Real/imaginary parts equal Poisson/conjugate-Poisson convolutions.
    Convolution with the triangular time window shifts z -> z+v*u.
    The principal square root implements the upper-half-plane boundary value.
    """
    tau_r = duration - 2 * tau_s
    if tau_s <= 0 or tau_r <= 0:
        raise ValueError("Require 0 < 2*tau_s < duration.")
    ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)
    u, weights = smoothing_rule(n, tau_s)
    x = np.asarray(xi)[..., None]

    def cauchy(a):
        z = x + speed * u + 1j * a
        q = speed * tau_r / z
        root_minus_one = q / (np.sqrt(1 + q) + 1)
        return (2j * D / (np.pi * tau_r) * root_minus_one) @ weights

    p, s = cauchy(ap * y), cauchy(ass * y)
    vx = (2 * p.real - (1 + ass**2) * s.real) / (2 * (1 - ass**2))
    vy = ((1 + ass**2) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * (1 - ass**2))
    return vx, vy


def direct_velocity(xi, y, speed=0.6, *, duration=T, tau_s=TAU_S):
    """Independent adaptive quadrature of the manuscript's real kernels."""
    tau_r = duration - 2 * tau_s
    breaks = np.unique([0, tau_s, 2 * tau_s, tau_r, tau_r + tau_s, duration])
    ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)

    def convolution(a, conjugate):
        def integrand(theta):
            distance = xi + speed * theta
            numerator = distance if conjugate else a
            return (
                speed
                * float(slip_rate(theta, duration=duration, tau_s=tau_s))
                * numerator
                / (np.pi * (distance**2 + a**2))
            )

        return sum(
            quad(integrand, left, right, epsabs=2e-11, epsrel=2e-11, limit=200)[0]
            for left, right in zip(breaks[:-1], breaks[1:])
        )

    pp, ps = convolution(ap * y, False), convolution(ass * y, False)
    qp, qs = convolution(ap * y, True), convolution(ass * y, True)
    return (
        (2 * pp - (1 + ass**2) * ps) / (2 * (1 - ass**2)),
        ((1 + ass**2) * qs - 2 * ap * ass * qp) / (2 * ass * (1 - ass**2)),
    )


def peak_values(eta, speed=0.6, n=128, extent=4, samples=3001, *, duration=T, tau_s=TAU_S):
    """Locate all sampled extrema, refine each, and retain component maxima."""
    length = speed * duration
    x = np.linspace(-extent * length, (extent - 1) * length, samples)
    fields = velocity(x, eta * length, speed, n, duration=duration, tau_s=tau_s)
    peaks = []
    for component, values in enumerate(fields):
        absolute = np.abs(values)
        indices = np.flatnonzero((absolute[1:-1] > absolute[:-2]) & (absolute[1:-1] > absolute[2:])) + 1
        candidates = [
            minimize_scalar(
                lambda z: (
                    -abs(velocity(z, eta * length, speed, n, duration=duration, tau_s=tau_s)[component])
                ),
                bounds=(x[i - 1], x[i + 1]),
                method="bounded",
                options={"xatol": 1e-13},
            )
            for i in indices
        ]
        best = min(candidates, key=lambda result: result.fun)
        assert max(absolute[0], absolute[-1]) < -best.fun
        peaks.append(
            {"xi_over_L": float(best.x / length), "amplitude_T_over_D": float(-best.fun * duration / D)}
        )
    return {
        "speed_over_cs": speed,
        "y_over_L": eta,
        "fp": peaks[0],
        "fn": peaks[1],
        "peak_ratio_fp_over_fn": peaks[0]["amplitude_T_over_D"] / peaks[1]["amplitude_T_over_D"],
    }
