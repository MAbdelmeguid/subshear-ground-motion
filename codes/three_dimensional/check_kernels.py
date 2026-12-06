"""Independent free-surface wave check and zero-contrast regression."""

from originals import fd3d as old
import json
from pathlib import Path
import numpy as np
from run_case import step_v, step_s, F

HERE = Path(__file__).resolve().parent


def homogeneous_regression():
    rng = np.random.default_rng(47)
    fields = [rng.normal(size=(9, 8, 11)).astype(F) * 0.01 for _ in range(9)]
    reference = [a.copy() for a in fields]
    ry = np.full(8, 0.001, F)
    ry[0] = 0
    rho, mu, lam = F(2.7), F(33.075), F(33.075)
    ones = [np.ones(n, F) for n in (9, 8, 11)]
    step_v(*fields, F(0.001), F(0.001), ry, ry, np.full(11, 1 / rho, F))
    old.step_v(*reference, F(0.001), F(0.001), ry, ry, F(1 / rho))
    step_s(
        *fields,
        F(0.001),
        F(0.001),
        ry,
        ry,
        np.full(11, lam, F),
        np.full(11, mu, F),
        np.full(11, mu, F),
        *ones,
    )
    old.step_s(*reference, F(0.001), F(0.001), ry, ry, lam, mu, *ones)
    error = max(float(np.max(abs(a - b))) for a, b in zip(fields, reference))
    assert error < 1e-7, error
    return error


def reflected_sh_wave():
    # An upward travelling plane SH Gaussian reflects with unchanged velocity
    # sign at z=0. This exact solution tests the free-surface ghost traction.
    dz, dt, cs, rho = 0.025, 0.001, 3.5, 2.7
    z = np.arange(0, 20 + dz / 2, dz)
    shape = (7, 7, len(z))
    fields = [np.zeros(shape, F) for _ in range(9)]
    vx, _, _, _, _, _, _, sxz, _ = fields
    pulse = lambda q: np.exp(-(((q - 5) / 0.5) ** 2))
    exact_v = lambda q, t: pulse(q + cs * t) + pulse(-q + cs * t)
    exact_s = lambda q, t: rho * cs * (pulse(q + cs * t) - pulse(-q + cs * t))
    vx[:] = exact_v(z, -dt / 2)
    sxz[:] = exact_s(z + dz / 2, 0)
    coeff = np.full(len(z), rho * cs * cs, F)
    irho = np.full(len(z), 1 / rho, F)
    ry = np.full(7, dt / 0.1, F)
    ry[0] = 0
    ones = [np.ones(n, F) for n in shape]
    max_traction = 0.0
    for n in range(3000):
        step_v(*fields, F(dt / 0.1), F(dt / dz), ry, ry, irho)
        # Periodic constant extension in x,y for this plane-wave test.
        for a in fields:
            a[:] = a[3, 3, :].copy()
        step_s(*fields, F(dt / 0.1), F(dt / dz), ry, ry, coeff, coeff, coeff, *ones)
        for a in fields:
            a[:] = a[3, 3, :].copy()
        max_traction = max(max_traction, float(abs(fields[5][3, 3, 0])))
    exact = exact_v(z, (2999 + 0.5) * dt)
    error = float(np.linalg.norm(vx[3, 3] - exact) / np.linalg.norm(exact))
    assert error < 0.015, error
    assert max_traction == 0
    return dict(
        relative_l2_error=error,
        sigma_zz_at_surface=max_traction,
        exact_solution="Upward Gaussian plus same-sign reflected velocity",
    )


if __name__ == "__main__":
    report = dict(
        homogeneous_max_absolute_difference=homogeneous_regression(),
        reflected_sh_wave=reflected_sh_wave(),
    )
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "kernel_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
