"""Independent causal frequency-wavenumber check of finite_yoffe_fd.py.

The finite-fault source has an analytic Fourier-Laplace transform. Complex
frequency omega+i*epsilon damps the causal time history before the FFT;
exp(epsilon*t) restores it after inversion. The FD calculation is independent.
"""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.special import jv

HERE = Path(__file__).resolve().parent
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


def run(
    speed=0.6,
    spatial_samples=64,
    time_samples=128,
    spatial_period=128.0,
    time_period=32.0,
    damping=0.5,
    end_time=24.0,
    ylines=(0.05, 0.1, 0.5),
    stations=(0.25, 0.5, 1.0, 2.0, 4.0, 6.0, 7.0, 7.5, 7.75),
    tag="",
):
    duration = 1 / speed
    dx, dt = 1 / spatial_samples, duration / time_samples
    nx, nt = int(round(spatial_period / dx)), int(round(time_period * time_samples))
    k = 2 * np.pi * np.fft.fftfreq(nx, dx)
    omegas = 2 * np.pi * np.fft.rfftfreq(nt, dt) + 1j * damping / duration
    indices = np.rint(np.array(stations) / dx).astype(int)
    assert np.allclose(indices * dx, stations)
    histories = np.zeros((len(ylines), len(stations), 2, len(omegas)), dtype=complex)
    t0 = time.perf_counter()
    for j, omega in enumerate(omegas):
        source = pulse_transform(omega * duration) * window_transform(k - omega / speed)
        gp = np.sqrt(k * k - omega * omega / 3)
        gs = np.sqrt(k * k - omega * omega)
        ks2 = omega * omega
        for a, y in enumerate(ylines):
            ep, es = np.exp(-gp * y), np.exp(-gs * y)
            hx = (2 * k * k * ep - (2 * k * k - ks2) * es) / (2 * ks2)
            hy = -1j * k * ((2 * k * k - ks2) * es - 2 * gp * gs * ep) / (2 * gs * ks2)
            histories[a, :, 0, j] = (np.fft.ifft(hx * source) / dx)[indices]
            histories[a, :, 1, j] = (np.fft.ifft(hy * source) / dx)[indices]
        if j % 512 == 0:
            print(
                f"Spectral v/cs={speed:g}: frequency {j}/{len(omegas)}, "
                f"{time.perf_counter() - t0:.1f}s",
                flush=True,
            )
    # irfft has the opposite time-transform sign to the manuscript convention.
    values = np.fft.irfft(histories.conj(), n=nt, axis=-1) / dt
    keep = int(round(end_time * time_samples)) + 1
    times = np.arange(keep) / time_samples
    values = values[..., :keep] * np.exp(damping * times) * duration
    assert np.all(np.isfinite(values))
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    path = output / f"finite_yoffe_spectral_v{speed:.2f}{tag}.npz"
    np.savez_compressed(
        path,
        **physical_parameters(),
        speed_over_cs=speed,
        y_over_L=ylines,
        station_x_over_L=stations,
        t_over_T=times,
        velocities_T_over_D=values,
        spatial_samples=spatial_samples,
        time_samples=time_samples,
        spatial_period_over_L=spatial_period,
        time_period_over_T=time_period,
        damping_times_T=damping,
        wall_seconds=time.perf_counter() - t0,
    )
    print(f"Wrote {path.name}, {time.perf_counter() - t0:.1f}s", flush=True)
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--spatial-samples", type=int, default=64)
    parser.add_argument("--time-samples", type=int, default=128)
    parser.add_argument("--time-period", type=float, default=32)
    parser.add_argument("--damping", type=float, default=0.5)
    parser.add_argument("--tag", default="")
    run(**vars(parser.parse_args()))
