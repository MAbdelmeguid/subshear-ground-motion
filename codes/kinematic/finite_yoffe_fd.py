"""Staggered-grid solution for a finite fault with a prescribed Yoffe pulse.

Run a named grid and rupture speed with run_case.py and cases.json.
Coordinates in the solver use vT as the unit of length. Saved velocity is in units of D/T.
"""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.special import betainc

HERE = Path(__file__).resolve().parent
import numba as nb

T_SECONDS = 15.0
TAU_S_SECONDS = 0.4
TAU_R_SECONDS = T_SECONDS - 2 * TAU_S_SECONDS
TAU_S_OVER_T = TAU_S_SECONDS / T_SECONDS
TAU_R_OVER_T = TAU_R_SECONDS / T_SECONDS
ACCELERATION_FACTOR = 1.3  # Tinti's approximate T_acc/tau_s, used in Figure 3.
L_OVER_vT = ACCELERATION_FACTOR * TAU_S_OVER_T
vT_OVER_L = 1 / L_OVER_vT


def physical_parameters():
    return {
        "T_seconds": T_SECONDS,
        "tau_s_seconds": TAU_S_SECONDS,
        "tau_R_seconds": TAU_R_SECONDS,
        "tau_s_over_T": TAU_S_OVER_T,
        "tau_R_over_T": TAU_R_OVER_T,
        "L_over_vT": L_OVER_vT,
        "manuscript_length_definition": "L=1.3*v*tau_s",
    }


CP = np.sqrt(3.0)
CS = 1.0
RHO = 1.0
MU = 1.0
LAM = RHO * (CP**2 - 2 * CS**2)


@nb.njit(parallel=True, fastmath=True, cache=True)
def step(vx, vy, sxx, syy, sxy, dtdx, dtdy, lam, mu, rho, damp):  # lam, mu, damp unused here
    nx, ny = vx.shape
    l2m = lam + 2 * mu
    # velocities from stresses
    for i in nb.prange(1, nx - 1):
        for j in range(1, ny - 1):
            vx[i, j] += ((sxx[i, j] - sxx[i - 1, j]) * dtdx + (sxy[i, j] - sxy[i, j - 1]) * dtdy) / rho
        for j in range(0, ny - 1):
            vy[i, j] += ((sxy[i + 1, j] - sxy[i, j]) * dtdx + (syy[i, j + 1] - syy[i, j]) * dtdy) / rho
    return 0


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_s(vx, vy, sxx, syy, sxy, dtdx, dtdy, lam, mu, damp):
    nx, ny = vx.shape
    l2m = lam + 2 * mu
    for i in nb.prange(1, nx - 1):
        for j in range(1, ny - 1):
            exx = (vx[i + 1, j] - vx[i, j]) * dtdx
            eyy = (vy[i, j] - vy[i, j - 1]) * dtdy
            sxx[i, j] += l2m * exx + lam * eyy
            syy[i, j] += lam * exx + l2m * eyy
        for j in range(0, ny - 1):
            sxy[i, j] += mu * ((vx[i, j + 1] - vx[i, j]) * dtdy + (vy[i, j] - vy[i - 1, j]) * dtdx)
    for i in nb.prange(nx):
        for j in range(ny):
            d = damp[i, j]
            if d < 1.0:
                vx[i, j] *= d
                vy[i, j] *= d
                sxx[i, j] *= d
                syy[i, j] *= d
                sxy[i, j] *= d
    return 0


def yoffe_moments(t, tau_r):
    """Zeroth and first incomplete moments of the unit-area singular Yoffe."""
    r = np.clip(np.asarray(t) / tau_r, 0, 1)
    angle = np.arcsin(np.sqrt(r))
    root = np.sqrt(r * (1 - r))
    mass = 2 / np.pi * (angle + root)
    moment = tau_r / (2 * np.pi) * (angle - root * (1 - 2 * r))
    return mass, moment


def window(x, fault_length=8.0, taper=0.5):
    x = np.asarray(x)
    left = np.sin(np.pi / 2 * np.clip(x / taper, 0, 1)) ** 2
    right = np.sin(np.pi / 2 * np.clip((fault_length - x) / taper, 0, 1)) ** 2
    return left * right


def yoffe_cumulative(q):
    """Exact cumulative unit-duration/unit-slip regularized Yoffe pulse."""
    q = np.asarray(q)
    ts, tr = TAU_S_OVER_T, TAU_R_OVER_T

    def second_primitive(t):
        mass, first = yoffe_moments(t, tr)
        second = tr**2 / 8 * betainc(2.5, 1.5, np.clip(t / tr, 0, 1))
        return 0.5 * (t * t * mass - 2 * t * first + second)

    result = (second_primitive(q) - 2 * second_primitive(q - ts) + second_primitive(q - 2 * ts)) / ts**2
    return np.where(q <= 0, 0.0, np.where(q >= 1, 1.0, np.clip(result, 0, 1)))


def run(
    speed=0.6,
    cells=80,
    fault_length=8.0,
    taper=0.5,
    margin=6.0,
    height=6.0,
    sponge=3.0,
    end_time=18.0,
    cfl=0.55,
    ylines=(0.05, 0.1, 0.5),
    stations=(0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 7.0, 7.5, 7.75),
    tag="",
    verbose=True,
):
    """end_time=t_end/T; coordinates and lengths are divided by vT."""
    dx = 1 / cells
    dt = cfl * dx / (CP * np.sqrt(2))
    duration = 1 / speed
    nt = int(np.ceil(end_time * duration / dt))
    xmin, xmax = -margin - sponge, fault_length + margin + sponge
    x = np.arange(round((xmax - xmin) / dx) + 1) * dx + xmin
    y = np.arange(round((height + sponge) / dx) + 1) * dx
    nx, ny = len(x), len(y)
    # The taper removes a discontinuity in final slip at the finite-fault ends.
    source_window = window(x, fault_length, taper)
    active = np.flatnonzero(source_window > 0)
    qtab = np.linspace(0, 1, 100001)
    cdf = yoffe_cumulative(qtab)
    smax = -3 * CP * np.log(1e-4) / (2 * sponge)
    sx = smax * (
        np.maximum((-margin - x) / sponge, 0) ** 2
        + np.maximum((x - fault_length - margin) / sponge, 0) ** 2
    )
    sy = smax * np.maximum((y - height) / sponge, 0) ** 2
    damp = np.exp(-(sx[:, None] + sy[None, :]) * dt)
    vx, vy, sxx, syy, sxy = [np.zeros((nx, ny)) for _ in range(5)]
    jl = np.rint(np.array(ylines) / dx).astype(int)
    il = np.rint((np.array(stations) - xmin) / dx).astype(int)
    assert np.all(jl >= 1) and np.all(il > 0) and np.all(il < nx - 1)
    save_every = max(1, int(round(0.004 * duration / dt)))
    ns = (nt - 1) // save_every + 1
    seismograms = np.zeros((len(jl), len(il), 2, ns))
    times = np.zeros(ns)
    peaks = np.zeros((len(jl), 2, nx))
    peak_times = np.zeros_like(peaks)
    final_slip = np.zeros(nx)
    snapshots = {}
    snapshot_step = int(round(4 * duration / dt - 0.5))
    sx_indices = np.flatnonzero((x >= -1) & (x <= fault_length + 1))
    sy_indices = np.flatnonzero(y <= 2)
    t0, m = time.perf_counter(), 0
    peaks_at_18 = None
    for it in range(nt):
        th = (it + 0.5) * dt
        step(vx, vy, sxx, syy, sxy, dt / dx, dt / dx, LAM, MU, RHO, damp)
        q = speed * th - x[active]
        # Spatial cell average of the travelling pulse, using its cumulative
        # integral. Multiplying by the smooth window is second-order accurate.
        rate = speed / dx * (np.interp(q + dx / 2, qtab, cdf) - np.interp(q - dx / 2, qtab, cdf))
        rate *= source_window[active]
        vx[:, 0] = 0.0
        vx[active, 0] = rate / 2
        final_slip[active] += rate * dt
        for a, j in enumerate(jl):
            # Collocate staggered vy onto the vx nodes, before measuring peaks.
            fy = 0.25 * (vy[:-2, j - 1] + vy[1:-1, j - 1] + vy[:-2, j] + vy[1:-1, j])
            for component, field, target in [(0, vx[1:-1, j], slice(1, -1)), (1, fy, slice(1, -1))]:
                absolute = np.abs(field) * duration
                larger = absolute > peaks[a, component, target]
                peak_times[a, component, target][larger] = th / duration
                np.maximum(peaks[a, component, target], absolute, out=peaks[a, component, target])
            if it % save_every == 0:
                seismograms[a, :, 0, m] = vx[il, j] * duration
                seismograms[a, :, 1, m] = fy[il - 1] * duration
        if it % save_every == 0:
            times[m] = th / duration
            m += 1
        if it == snapshot_step:
            # Collocated snapshot on vx nodes strictly above the fault.
            fy_grid = 0.25 * (vy[:-2, :-2] + vy[1:-1, :-2] + vy[:-2, 1:-1] + vy[1:-1, 1:-1])
            iy = sy_indices[sy_indices > 0]
            snapshots = dict(
                snapshot_x=x[sx_indices],
                snapshot_y=y[iy],
                snapshot_vx_T_over_D=vx[np.ix_(sx_indices, iy)] * duration,
                snapshot_vy_T_over_D=fy_grid[np.ix_(sx_indices - 1, iy - 1)] * duration,
                snapshot_t_over_T=th / duration,
            )
        if peaks_at_18 is None and th / duration >= 18:
            peaks_at_18 = peaks.copy()
        step_s(vx, vy, sxx, syy, sxy, dt / dx, dt / dx, LAM, MU, damp)
        if verbose and it % max(1, nt // 8) == 0:
            print(
                f"v/cs={speed:g}, n={cells}: t/T={th / duration:.2f}/{end_time:g}, "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    assert np.all(np.isfinite(peaks))
    slip_error = float(np.max(np.abs(final_slip - source_window)))
    assert slip_error < 1e-5, slip_error
    region = np.flatnonzero((x >= 0) & (x <= fault_length))
    result = dict(
        **physical_parameters(),
        speed_over_cs=speed,
        cells_per_L=cells,
        dx_over_L=dx,
        dt_over_T=dt / duration,
        fault_length_over_L=fault_length,
        taper_over_L=taper,
        margin_over_L=margin,
        height_over_L=height,
        sponge_over_L=sponge,
        t_over_T=times[:m],
        y_over_L=y[jl],
        station_x_over_L=x[il],
        velocities_T_over_D=seismograms[..., :m],
        x_over_L=x[region],
        peaks_T_over_D=peaks[:, :, region],
        peak_times_over_T=peak_times[:, :, region],
        final_slip_over_D=final_slip[region],
        source_window=source_window[region],
        source_slip_max_error=slip_error,
        nx=nx,
        ny=ny,
        nt=nt,
        wall_seconds=time.perf_counter() - t0,
        **snapshots,
    )
    if peaks_at_18 is not None:
        result["peaks_at_18T"] = peaks_at_18[:, :, region]
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    path = output / f"finite_yoffe_v{speed:.2f}_n{cells}{tag}.npz"
    np.savez_compressed(path, **result)
    print(
        f"Wrote {path.name}: {nx}x{ny}, {nt} steps, "
        f"{result['wall_seconds']:.1f}s; slip error={slip_error:.2e}",
        flush=True,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--cells", type=int, default=80)
    parser.add_argument("--margin", type=float, default=6)
    parser.add_argument("--height", type=float, default=6)
    parser.add_argument("--sponge", type=float, default=3)
    parser.add_argument("--end-time", type=float, default=18)
    parser.add_argument("--tag", default="")
    run(**vars(parser.parse_args()))
