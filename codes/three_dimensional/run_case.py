"""Finite 3D Yoffe rupture: matched homogeneous and shallow-layer controls.

Units: km, s, km/s, density Mg/m^3; slip in m and velocity in m/s.
Run with the existing scientific Python environment; no LaTeX is invoked.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

HERE = Path(__file__).resolve().parent
import numba as nb

F = np.float32


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_v(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, rx, rz, ryn, ryh, irho):
    nx, ny, nz = vx.shape
    for i in nb.prange(1, nx - 1):
        for j in range(0, ny - 1):
            for k in range(0, nz - 1):
                if j > 0:
                    dzx = 2 * sxz[i, j, 0] * rz if k == 0 else (sxz[i, j, k] - sxz[i, j, k - 1]) * rz
                    vx[i, j, k] += irho[k] * (
                        (sxx[i, j, k] - sxx[i - 1, j, k]) * rx
                        + (sxy[i, j, k] - sxy[i, j - 1, k]) * ryn[j]
                        + dzx
                    )
                    vz[i, j, k] += irho[k] * (
                        (sxz[i + 1, j, k] - sxz[i, j, k]) * rx
                        + (syz[i, j, k] - syz[i, j - 1, k]) * ryn[j]
                        + (szz[i, j, k + 1] - szz[i, j, k]) * rz
                    )
                dzy = 2 * syz[i, j, 0] * rz if k == 0 else (syz[i, j, k] - syz[i, j, k - 1]) * rz
                vy[i, j, k] += irho[k] * (
                    (sxy[i + 1, j, k] - sxy[i, j, k]) * rx
                    + (syy[i, j + 1, k] - syy[i, j, k]) * ryh[j]
                    + dzy
                )
    return 0


@nb.njit(parallel=True, fastmath=True, cache=True)
def step_s(vx, vy, vz, sxx, syy, szz, sxy, sxz, syz, rx, rz, ryn, ryh, lam, mu, muh, dmx, dmy, dmz):
    nx, ny, nz = vx.shape
    for i in nb.prange(1, nx - 1):
        for j in range(0, ny - 1):
            for k in range(0, nz - 1):
                la = lam[k]
                m = mu[k]
                mh = muh[k]
                l2m = la + 2 * m
                nu_ = la / l2m
                E = m * (3 * la + 2 * m) / (la + m)
                exx = (vx[i + 1, j, k] - vx[i, j, k]) * rx
                if j == 0 and k == 0:
                    sxx[i, j, k] += E * exx
                elif j == 0:  # sigma_yy = 0 on the fault plane; v_z = 0 there
                    eyy = -nu_ * exx
                    sxx[i, j, k] += l2m * exx + la * eyy
                    szz[i, j, k] += la * (exx + eyy)
                elif k == 0:  # free surface: sigma_zz = 0
                    eyy = (vy[i, j, k] - vy[i, j - 1, k]) * ryn[j]
                    ezz = -nu_ * (exx + eyy)
                    sxx[i, j, k] += l2m * exx + la * (eyy + ezz)
                    syy[i, j, k] += l2m * eyy + la * (exx + ezz)
                else:
                    eyy = (vy[i, j, k] - vy[i, j - 1, k]) * ryn[j]
                    ezz = (vz[i, j, k] - vz[i, j, k - 1]) * rz
                    tr = la * (exx + eyy + ezz)
                    sxx[i, j, k] += tr + 2 * m * exx
                    syy[i, j, k] += tr + 2 * m * eyy
                    szz[i, j, k] += tr + 2 * m * ezz
                sxy[i, j, k] += m * (
                    (vx[i, j + 1, k] - vx[i, j, k]) * ryh[j] + (vy[i, j, k] - vy[i - 1, j, k]) * rx
                )
                sxz[i, j, k] += mh * (
                    (vx[i, j, k + 1] - vx[i, j, k]) * rz + (vz[i, j, k] - vz[i - 1, j, k]) * rx
                )
                syz[i, j, k] += mh * (
                    (vy[i, j, k + 1] - vy[i, j, k]) * rz + (vz[i, j + 1, k] - vz[i, j, k]) * ryh[j]
                )
    for i in nb.prange(nx):
        for j in range(ny):
            dxy = dmx[i] * dmy[j]
            for k in range(nz):
                d = dxy * dmz[k]
                if d < 1.0:
                    vx[i, j, k] *= d
                    vy[i, j, k] *= d
                    vz[i, j, k] *= d
                    sxx[i, j, k] *= d
                    syy[i, j, k] *= d
                    szz[i, j, k] *= d
                    sxy[i, j, k] *= d
                    sxz[i, j, k] *= d
                    syz[i, j, k] *= d
    return 0


def ygrid(dy0, growth, dymax, ymax):
    y = [0.0]
    d = dy0
    while y[-1] < ymax:
        y.append(y[-1] + d)
        d = min(d * growth, dymax)
    return np.array(y)


def yoffe_moments(t, tau_r):
    """Zeroth and first incomplete moments of the unit-area singular Yoffe."""
    r = np.clip(np.asarray(t) / tau_r, 0, 1)
    angle = np.arcsin(np.sqrt(r))
    root = np.sqrt(r * (1 - r))
    mass = 2 / np.pi * (angle + root)
    moment = tau_r / (2 * np.pi) * (angle - root * (1 - 2 * r))
    return mass, moment


def slip_rate(theta, *, duration, tau_s):
    """Exact triangular convolution expressed through incomplete moments."""
    tau_r = duration - 2 * tau_s
    if tau_s <= 0 or tau_r <= 0:
        raise ValueError("Require 0 < 2*tau_s < duration.")
    theta = np.asarray(theta)
    f0, m0 = yoffe_moments(theta, tau_r)
    f1, m1 = yoffe_moments(theta - tau_s, tau_r)
    f2, m2 = yoffe_moments(theta - 2 * tau_s, tau_r)
    value = (
        1.0 / tau_s**2 * (theta * (f0 - f1) - (m0 - m1) + (2 * tau_s - theta) * (f1 - f2) + (m1 - m2))
    )
    assert np.min(value) > -1e-10, "Unexpected negative slip rate"
    return np.where((theta > 0) & (theta < duration), np.maximum(value, 0), 0.0)


def run(
    tau_s=0.4,
    layered=False,
    dx=0.25,
    dz=0.25,
    dy0=0.05,
    growth=1.07,
    dymax=0.5,
    y_extent=12.0,
    margin=10.0,
    sponge=8.0,
    z_extent=25.0,
    nmax=None,
    tag=None,
    t_extra=12.0,
    fault_length=80.0,
    fault_depth=15.0,
    station=40.0,
    duration=15.0,
    domain_length=None,
):
    cs, rho, speed, slip = 3.5, 2.7, 2.1, 1.0
    domain_length = fault_length if domain_length is None else domain_length
    assert domain_length >= fault_length > 0
    assert 0 < 2 * tau_s < duration
    cp = np.sqrt(3) * cs
    layer_cs, layer_depth, transition = (2.8 if layered else cs), 2.0, 1.0

    def shear_velocity(z):
        q = np.clip((z - layer_depth) / transition, 0.0, 1.0)
        return layer_cs + (cs - layer_cs) * q * q * (3 - 2 * q)

    x = np.arange(-margin - sponge, domain_length + margin + sponge + dx / 2, dx)
    z = np.arange(0.0, z_extent + sponge + dz / 2, dz)
    y = ygrid(dy0, growth, dymax, y_extent + sponge)
    yh = (y[1:] + y[:-1]) / 2
    shape = len(x), len(y), len(z)
    dt = 0.8 / (cp * np.sqrt(1 / dx**2 + 1 / dz**2 + 1 / dy0**2))
    end = fault_length / speed + duration + t_extra
    nt = int(np.ceil(end / dt)) if nmax is None else nmax
    ryh = np.zeros(len(y), F)
    ryn = ryh.copy()
    ryh[:-1] = dt / np.diff(y)
    ryn[1:-1] = dt / np.diff(yh)
    mu = (rho * shear_velocity(z) ** 2).astype(F)
    lam = mu.copy()  # cp/cs=sqrt(3) at every depth
    muh = (rho * shear_velocity(z + dz / 2) ** 2).astype(F)
    irho = np.full(len(z), 1 / rho, F)
    sigma_max = -3 * cp * np.log(1e-5) / (2 * sponge)

    def profile(d):
        return sigma_max * np.clip(d / sponge, 0, None) ** 2

    dmx = np.exp(-(profile(-margin - x) + profile(x - domain_length - margin)) * dt).astype(F)
    dmy = np.exp(-profile(y - y_extent) * dt).astype(F)
    dmz = np.exp(-profile(z - z_extent) * dt).astype(F)
    fields = [np.zeros(shape, F) for _ in range(9)]
    vx, vy, vz, sxx, syy, szz, sxy, sxz, syz = fields
    taper_x, taper_z = 0.5 * speed * duration, 2.0

    def taper(distance, width):
        return np.sin(0.5 * np.pi * np.clip(distance / width, 0.0, 1.0)) ** 2

    wf = taper(x, taper_x) * taper(fault_length - x, taper_x)
    wz = taper(fault_depth - z, taper_z)
    ii = np.flatnonzero(wf > 0)
    kk = np.flatnonzero(wz > 0)
    source_i = slice(ii[0], ii[-1] + 1)
    source_k = slice(0, kk[-1] + 1)
    amplitude = slip * wf[source_i, None] * wz[None, source_k]
    theta = np.linspace(0, duration, 150001)
    rate = slip_rate(theta, duration=duration, tau_s=tau_s)
    integral = cumulative_trapezoid(rate, theta, initial=0)
    assert abs(integral[-1] - 1) < 2e-7
    # Average the source over each x cell; avoids point sampling a moving front.
    cell_time = dx / speed
    station_offset = fault_length / 16
    stations = np.array([station - station_offset, station, station + station_offset])
    ist = np.array([np.argmin(abs(x - s)) for s in stations])
    jo = np.flatnonzero(y <= y_extent)
    weights = np.zeros(len(y))
    weights[1:-1] = (y[1:-1] - yh[:-1]) / np.diff(yh)
    planes = [0, np.argmin(abs(z - fault_depth / 2))]
    maxima = np.zeros((2, 2, len(ist), len(jo)), F)
    minima = np.zeros_like(maxima)
    peak_times = np.zeros_like(maxima)
    hist_stride = max(1, int(round(0.025 / dt)))
    histories = np.zeros((2, 2, len(ist), len(jo), nt // hist_stride + 1), F)
    times = np.zeros(histories.shape[-1])

    def record_plane(k):
        px = vx[ist, :, k]
        # vy lies at (x_i+dx/2, y_{j+1/2}); first collocate in x,
        # then interpolate on the nonuniform y grid. The supplied Yoffe
        # driver incorrectly averaged in y twice and is preserved in originals/.
        py = 0.5 * (vy[ist - 1, :, k] + vy[ist, :, k])
        py_node = np.empty_like(py)
        py_node[:, 0] = py[:, 0]
        py_node[:, 1:-1] = (1 - weights[1:-1]) * py[:, :-2] + weights[1:-1] * py[:, 1:-1]
        py_node[:, -1] = py[:, -2]
        return np.stack((px[:, jo], py_node[:, jo]))

    rx, rz = F(dt / dx), F(dt / dz)
    start = time.monotonic()
    m = 0
    print(
        json.dumps(
            dict(tag=tag, shape=shape, nt=nt, dt=dt, field_memory_GB=9 * np.prod(shape) * 4 / 1e9)
        ),
        flush=True,
    )
    for it in range(nt):
        th = (it + 0.5) * dt
        step_v(*fields, rx, rz, ryn, ryh, irho)
        age = th - x[source_i] / speed
        source = (
            np.interp(age + cell_time / 2, theta, integral, left=0, right=1)
            - np.interp(age - cell_time / 2, theta, integral, left=0, right=1)
        ) / cell_time
        vx[source_i, 0, source_k] = (0.5 * source[:, None] * amplitude).astype(F)
        for q, k in enumerate(planes):
            values = record_plane(k)
            previous = np.maximum(maxima[q], -minima[q])
            peak_times[q][abs(values) > previous] = th
            np.maximum(maxima[q], values, out=maxima[q])
            np.minimum(minima[q], values, out=minima[q])
            if it % hist_stride == 0:
                histories[q, ..., m] = values
        if it % hist_stride == 0:
            times[m] = th
            m += 1
        step_s(*fields, rx, rz, ryn, ryh, lam, mu, muh, dmx, dmy, dmz)
        if it % 200 == 0 or it == nt - 1:
            assert np.isfinite(maxima).all()
            print(f"{tag}: {it + 1}/{nt} t={th:.2f}s wall={time.monotonic() - start:.1f}s", flush=True)
    metadata = dict(
        tag=tag,
        tau_s=tau_s,
        T=duration,
        D=slip,
        v=speed,
        cs=cs,
        cp=cp,
        rho=rho,
        layer_cs=layer_cs,
        layer_depth=layer_depth,
        transition=transition,
        layered=layered,
        L=1.3 * speed * tau_s,
        fault_length=fault_length,
        fault_depth=fault_depth,
        taper_x=taper_x,
        domain_length=domain_length,
        taper_z=taper_z,
        dx=dx,
        dz=dz,
        dy0=dy0,
        growth=growth,
        dymax=dymax,
        y_extent=y_extent,
        margin=margin,
        sponge=sponge,
        z_extent=z_extent,
        dt=dt,
        end_time=nt * dt,
        nt=nt,
        shape=shape,
        source_integral=float(integral[-1]),
        wall_seconds=time.monotonic() - start,
        peak_definition="Separate absolute maxima at every time step",
        geometry="3D half-space; vertical finite fault; prescribed depth-independent arrival x/v",
        layer_profile="Constant cs to 2 km; cubic smoothstep to basement across next 1 km",
    )
    if tag:
        (HERE / "results").mkdir(exist_ok=True)
        np.savez_compressed(
            HERE / "results" / f"{tag}.npz",
            metadata=json.dumps(metadata),
            x=x[ist],
            y=y[jo],
            z=z[planes],
            t=times[:m],
            histories=histories[..., :m],
            maxima=maxima,
            minima=minima,
            peak_times=peak_times,
        )
        (HERE / "results" / f"{tag}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    cases = json.loads((HERE / "cases.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["paper", *cases])
    name = parser.parse_args().case
    tags = [tag for tag in cases if tag.endswith("_expanded2")] if name == "paper" else [name]
    for tag in tags:
        run(tag=tag, **cases[tag])
    if name == "paper":
        from export_data import main as export

        export()


if __name__ == "__main__":
    main()
