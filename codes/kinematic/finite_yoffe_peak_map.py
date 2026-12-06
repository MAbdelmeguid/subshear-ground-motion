"""Resolve the finite-fault peak-ratio map with the causal spectral solver.

The source, transforms and conventions are those of finite_yoffe_spectral.py.
The vertical coordinate is evaluated analytically, avoiding FD interpolation
between the fault and its first grid row. Independent y batches use processes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import numpy as np
from scipy.fft import ifft, irfft

HERE = Path(__file__).resolve().parent
from scipy.special import jv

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


def window_transform(q, fault_length=8.0, taper=0.5):
    """Transform int w(x)*exp(-i*q*x) dx, for the cosine-tapered window.

    w is the convolution of a length (fault_length-taper) rectangle and a
    unit-area sine window of width taper. Complex q avoids removable poles.
    """
    return (
        (fault_length - taper)
        * np.exp(-1j * q * fault_length / 2)
        * np.sinc(q * (fault_length - taper) / (2 * np.pi))
        * np.cos(q * taper / 2)
        / (1 - (q * taper / np.pi) ** 2)
    )


def pulse_transform(omega_T):
    """Transform int r(q)*exp(i*omega_T*q) dq for the unit-duration pulse."""
    tr, ts = TAU_R_OVER_T, TAU_S_OVER_T
    z = omega_T * tr / 2
    return (
        np.exp(1j * omega_T * (tr / 2 + ts))
        * (jv(0, z) - 1j * jv(1, z))
        * np.sinc(omega_T * ts / (2 * np.pi)) ** 2
    )


OUT = HERE / "results" / "peak_maps"
STATIONS = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 7.0, 7.5, 7.75])
X = np.unique(np.r_[np.arange(257) / 32, np.arange(129) / 128, 7 + np.arange(65) / 64])
Y = np.unique(
    np.r_[
        np.geomspace(0.1, 20, 49),
        0.3,
        0.45,
        0.5,
        0.55,
        0.5938268135247646,
        0.65,
        0.8,
        np.array([0.05, 0.1, 0.5]) * vT_OVER_L,
    ]
)


def group(
    speed, heights, spatial_samples=128, time_samples=512, period=64.0, damping=0.25, tag="", x=X
):
    start = time.perf_counter()
    heights = np.asarray(heights)
    x = np.asarray(x)
    dx = 1 / spatial_samples
    duration = 1 / speed
    dt = duration / time_samples
    nx = 128 * spatial_samples
    nt = round(period * time_samples)
    k = 2 * np.pi * np.fft.fftfreq(nx, dx)[None, :]
    omega = 2 * np.pi * np.fft.rfftfreq(nt, dt) + 1j * damping / duration
    all_x = np.unique(np.r_[x, STATIONS])
    indices = np.rint(all_x / dx).astype(int)
    assert np.allclose(indices * dx, all_x)
    history = np.empty((len(heights), 2, len(all_x), len(omega)), dtype=complex)
    for j in range(0, len(omega), 64):
        om = omega[j : j + 64, None]
        source = pulse_transform(om * duration) * window_transform(k - om / speed)
        gp = np.sqrt(k * k - om * om / 3)
        gs = np.sqrt(k * k - om * om)
        ks2 = om * om
        for a, height in enumerate(heights):
            y = height * L_OVER_vT
            ep, es = np.exp(-gp * y), np.exp(-gs * y)
            hx = (2 * k * k * ep - (2 * k * k - ks2) * es) / (2 * ks2)
            hy = -1j * k * ((2 * k * k - ks2) * es - 2 * gp * gs * ep) / (2 * gs * ks2)
            history[a, 0, :, j : j + len(om)] = (
                ifft(hx * source, axis=-1, workers=1)[:, indices] / dx
            ).T
            history[a, 1, :, j : j + len(om)] = (
                ifft(hy * source, axis=-1, workers=1)[:, indices] / dx
            ).T
    keep = 18 * time_samples + 1
    t = np.arange(keep) / time_samples
    station_indices = np.searchsorted(all_x, STATIONS)
    map_indices = np.searchsorted(all_x, x)
    peaks = []
    times = []
    seis = []
    tails = []
    prearrival = []
    for a in range(len(heights)):
        values = irfft(history[a].conj(), n=nt, axis=-1, workers=1)[..., :keep] / dt
        values *= duration * np.exp(damping * t)
        assert np.all(np.isfinite(values))
        magnitude = abs(values)
        imax = np.argmax(magnitude, axis=-1)
        amp = np.take_along_axis(magnitude, imax[..., None], axis=-1)[..., 0]
        # Parabolic interpolation of each sampled absolute maximum, checked
        # against doubled temporal sampling in the convergence run.
        valid = (imax > 0) & (imax < keep - 1)
        c = np.clip(imax, 1, keep - 2)
        lo = np.take_along_axis(magnitude, (c - 1)[..., None], axis=-1)[..., 0]
        mid = np.take_along_axis(magnitude, c[..., None], axis=-1)[..., 0]
        hi = np.take_along_axis(magnitude, (c + 1)[..., None], axis=-1)[..., 0]
        denom = lo - 2 * mid + hi
        shift = np.divide(0.5 * (lo - hi), denom, out=np.zeros_like(mid), where=valid & (denom < 0))
        shift = np.clip(shift, -0.5, 0.5)
        interp = mid - 0.25 * (lo - hi) * shift
        amp = np.where(valid, np.maximum(amp, interp), amp)
        peaks.append(amp[:, map_indices])
        times.append((imax + shift)[:, map_indices] / time_samples)
        seis.append(values[:, station_indices])
        tails.append(
            np.max(magnitude[..., int(16 * time_samples) :], axis=-1)[:, map_indices]
            / amp[:, map_indices]
        )
        prearrival.append(float(np.max(abs(values[..., 0]))))
    result = dict(
        **physical_parameters(),
        speed_over_cs=speed,
        spatial_samples=spatial_samples,
        time_samples=time_samples,
        time_period_over_T=period,
        damping_times_T=damping,
        spatial_period_over_vT=128.0,
        x_over_vT=x,
        x_over_L=x * vT_OVER_L,
        y_over_L=heights,
        station_x_over_vT=STATIONS,
        station_x_over_L=STATIONS * vT_OVER_L,
        t_over_T=t,
        peaks_T_over_D=np.array(peaks),
        peak_times_over_T=np.array(times),
        velocities_T_over_D=np.array(seis),
        last_2T_peak_fraction=np.array(tails),
        initial_absolute_velocity=np.array(prearrival),
        wall_seconds=time.perf_counter() - start,
        method="Causal frequency-wavenumber solution of the prescribed finite-fault source",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"v{speed:.2f}_n{spatial_samples}_t{time_samples}_y{heights[0]:.8f}{tag}.npz"
    np.savez_compressed(OUT / name, **result)
    return str(OUT / name), time.perf_counter() - start


def run(
    spatial_samples=128,
    time_samples=512,
    workers=8,
    speeds=(0.6, 0.9),
    test=False,
    near_field=False,
    period=64.0,
    damping=0.25,
):
    jobs = []
    for speed in speeds:
        heights = (
            np.array([0.1, 0.3, 0.5938268135247646, 2.8846153846153846])
            if test
            else (Y[Y <= 0.4] if near_field else Y)
        )
        for a in range(0, len(heights), 4):
            ys = heights[a : a + 4]
            name = (
                OUT
                / f"v{speed:.2f}_n{spatial_samples}_t{time_samples}_y{ys[0]:.8f}{'_test' if test else ''}.npz"
            )
            if name.exists():
                with np.load(name) as saved:
                    if (
                        np.array_equal(saved["y_over_L"], ys)
                        and saved["time_period_over_T"] == period
                        and saved["damping_times_T"] == damping
                    ):
                        print("Reusing", name.name, flush=True)
                        continue
            jobs.append(
                (speed, ys, spatial_samples, time_samples, period, damping, "_test" if test else "")
            )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(group, *job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            name, seconds = future.result()
            print(f"{i}/{len(jobs)}: {Path(name).name}, {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial-samples", type=int, default=128)
    parser.add_argument("--time-samples", type=int, default=512)
    parser.add_argument("--period", type=float, default=64.0)
    parser.add_argument("--damping", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.6, 0.9])
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--near-field", action="store_true")
    run(**vars(parser.parse_args()))
