"""Steady P/Q reconstruction of a saved instantaneous FD slip-rate profile.

The full spatial snapshot is interpolated to t_rup(station). Its two fronts
and interior are retained, without a fitted tail, taper, or imposed healing.
It is then treated as a frozen, translating profile in the manuscript's
steady kernels. This is a kinematic diagnostic, not a steady solution of
the bilateral, growing FD crack. The measured propagation speed is the
same 30..60 ell_0 fit used for the existing distance-weakening reference.

FFT convolution only locates candidate peaks. Final component peaks use
the exact Cauchy integral of the piecewise-linear sampled slip rate.
No FD solver, JIT compiler, or TeX compiler is invoked.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import fftconvolve
from analyze_scaled import load, mean_speed, zone_width, ratio_profile, RESULTS

HERE = Path(__file__).resolve().parent
R0_OVER_ELL0 = 9 * np.pi / (32 * (1 - 0.25))
TARGET_X_OVER_R0 = 40.0
TAGS = ["scaled15", "scaled20", "scaled30"]


def snapshot(d, station):
    """Interpolate stored spatial profiles to the receiver's rupture time."""
    tr = float(np.interp(station, d["x"], d["trup"]))
    j = int(np.searchsorted(d["t"], tr))
    if not 0 < j < len(d["t"]):
        raise ValueError("Rupture time is outside the saved snapshots.")
    weight = float((tr - d["t"][j - 1]) / (d["t"][j] - d["t"][j - 1]))
    V = (1 - weight) * d["V"][j - 1].astype(float) + weight * d["V"][j].astype(float)
    return (
        d["x"].astype(float) - station,
        V,
        dict(
            t_rup=tr,
            bracket_times=d["t"][j - 1 : j + 1].tolist(),
            interpolation_weight=weight,
            saved_time_step=float(d["t"][j] - d["t"][j - 1]),
        ),
    )


class MeasuredProfile:
    def __init__(self, xi, V):
        self.xi = np.asarray(xi, dtype=float)
        self.V = np.asarray(V, dtype=float)
        self.h = float(self.xi[1] - self.xi[0])
        assert np.allclose(np.diff(self.xi), self.h)
        self.a, self.b = self.xi[:-1], self.xi[1:]
        self.width = self.b - self.a
        self.slope = np.diff(self.V) / self.width
        self._search_grids = {}

    def analytic(self, z):
        """P*V+i Q*V = (i/pi) integral V(s)/(z-s) ds, Im z>0."""
        z = complex(z)
        assert z.imag > 0
        log_ratio = np.log1p(self.width / (z - self.b))
        terms = (self.V[:-1] + self.slope * (z - self.a)) * log_ratio - self.slope * self.width
        return 1j * np.sum(terms) / np.pi

    def velocity(self, xi, y, speed):
        ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)
        p = self.analytic(xi + 1j * ap * y)
        s = self.analytic(xi + 1j * ass * y)
        return np.array(
            [
                (2 * p.real - (1 + ass**2) * s.real) / (2 * (1 - ass**2)),
                ((1 + ass**2) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * (1 - ass**2)),
            ]
        )

    def sampled_field(self, y, speed, refinement=2, padding=128.0):
        key = (refinement, padding)
        if key not in self._search_grids:
            h = self.h / refinement
            count = round((self.xi[-1] - self.xi[0] + 2 * padding) / h) + 1
            x = self.xi[0] - padding + np.arange(count) * h
            values = np.interp(x, self.xi, self.V, left=0.0, right=0.0)
            offsets = np.arange(-count + 1, count) * h
            self._search_grids[key] = (x, values, offsets, h)
        x, values, offsets, h = self._search_grids[key]
        ap, ass = np.sqrt(1 - speed**2 / 3), np.sqrt(1 - speed**2)
        p, s = [
            fftconvolve(values, 1j / (np.pi * (offsets + 1j * a * y)), mode="same") * h
            for a in [ap, ass]
        ]
        field = np.array(
            [
                (2 * p.real - (1 + ass**2) * s.real) / (2 * (1 - ass**2)),
                ((1 + ass**2) * s.imag - 2 * ap * ass * p.imag) / (2 * ass * (1 - ass**2)),
            ]
        )
        return x, field

    def peaks(self, y, speed, refinement=2, padding=128.0):
        x, field = self.sampled_field(y, speed, refinement, padding)
        amps, positions = [], []
        for k in [0, 1]:
            f = np.abs(field[k])
            ids = np.flatnonzero((f[1:-1] >= f[:-2]) & (f[1:-1] >= f[2:])) + 1
            ids = ids[f[ids] >= 0.8 * f.max()]
            candidates = []
            for j in ids:
                opt = minimize_scalar(
                    lambda u: -abs(self.velocity(u, y, speed)[k]),
                    bounds=(x[j - 1], x[j + 1]),
                    method="bounded",
                    options={"xatol": 1e-9},
                )
                candidates.append((-float(opt.fun), float(opt.x)))
            if not candidates:
                raise ValueError("No interior component maximum found.")
            amp, pos = max(candidates)
            assert max(f[0], f[-1]) < 0.2 * amp, "Peak search interval is too short."
            amps.append(amp)
            positions.append(pos)
        return dict(ratio=amps[0] / amps[1], peaks=amps, positions=positions)

    def quadrature_check(self, z):
        """Independent 16-point Gauss integration on every source segment."""
        nodes, weights = np.polynomial.legendre.leggauss(16)
        s = self.a[:, None] + 0.5 * self.width[:, None] * (nodes + 1)
        V = self.V[:-1, None] + self.slope[:, None] * (s - self.a[:, None])
        integral = np.sum(0.5 * self.width[:, None] * weights * V / (z - s)) * 1j / np.pi
        error = float(abs(integral - self.analytic(z)) / abs(integral))
        assert error < 1e-9, error
        return dict(z=str(z), relative_error=error)


def main():
    rows, snapshots, checks = [], {}, []
    for tag in TAGS:
        d = load(tag)
        # Match the peak-map receiver, arrival time, and slip-rate snapshot to one FD node.
        ix = np.argmin(abs(d["x"] - TARGET_X_OVER_R0 * R0_OVER_ELL0))
        station = float(d["x"][ix])
        speed, R = mean_speed(d), zone_width(d, station)
        xi, V, extraction = snapshot(d, station)
        profile = MeasuredProfile(xi, V)
        y_max = 0.1 * station
        ys = np.geomspace(0.25, y_max, 85)
        values = [profile.peaks(float(y), speed) for y in ys]
        ratios = np.array([row["ratio"] for row in values])
        crosses = np.flatnonzero((ratios[:-1] > 1) & (ratios[1:] <= 1))
        boundary = None
        if len(crosses):
            j = crosses[0]
            boundary = float(
                brentq(lambda y: profile.peaks(y, speed)["ratio"] - 1, ys[j], ys[j + 1], xtol=1e-7)
            )
        validation = []
        for y in [0.25, 1.0, y_max]:
            a = profile.peaks(y, speed)
            b = profile.peaks(y, speed, refinement=4, padding=256.0)
            delta = float(abs(a["ratio"] / b["ratio"] - 1))
            assert delta < 1e-5, delta
            z = a["positions"][1] + 1j * np.sqrt(1 - speed**2) * y
            validation.append(
                dict(
                    y_over_ell0=y,
                    refined_search_relative_ratio_change=delta,
                    independent_integral=profile.quadrature_check(z),
                )
            )
        yfd, rfd = ratio_profile(d, station)
        keep = yfd <= y_max
        prediction = [profile.peaks(float(y), speed)["ratio"] for y in yfd[keep]]
        source = RESULTS / f"{tag}_n16.npz"
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        rows.append(
            dict(
                tag=tag,
                speed=speed,
                x_over_ell0=station,
                R_over_ell0=R,
                extraction=extraction,
                source_file=source.name,
                source_sha256=digest,
                y_over_ell0=ys.tolist(),
                y_over_R=(ys / R).tolist(),
                ratio=ratios.tolist(),
                peaks=[row["peaks"] for row in values],
                peak_positions_xi_over_ell0=[row["positions"] for row in values],
                y_star_over_ell0=boundary,
                y_star_over_R=None if boundary is None else boundary / R,
                comparison=dict(
                    y_over_R=(yfd[keep] / R).tolist(),
                    FD_ratio=rfd[keep].tolist(),
                    reconstructed_ratio=prediction,
                ),
            )
        )
        snapshots[f"{tag}_xi"] = xi
        snapshots[f"{tag}_slip_rate"] = V
        checks.append(dict(tag=tag, checks=validation))
        print(tag, "x/ell0", station, "R", R, "boundary y/R", rows[-1]["y_star_over_R"], flush=True)
    report = dict(
        target_x_over_R0=TARGET_X_OVER_R0,
        station_over_ell0=rows[0]["x_over_ell0"],
        method="Full spatial slip-rate snapshot at t_rup(x), linearly interpolated in time and space; steady P/Q kernels with the measured speed.",
        assumptions="Frozen translating profile; retains both fronts of the measured bilateral crack. Not a steady dynamic solution or an exact decomposition of unsteadiness.",
        fitting="None; no taper, imposed healing, or tail extrapolation.",
        speed_definition="Reciprocal slope of rupture times on x/ell0=30..60, unchanged from the distance-weakening reference.",
        cases=rows,
        verification=checks,
    )
    (RESULTS / "measured_profile_reference.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(RESULTS / "measured_profile_snapshots.npz", **snapshots)
    print("Saved measured-profile reconstruction and numerical checks.", flush=True)


if __name__ == "__main__":
    main()
