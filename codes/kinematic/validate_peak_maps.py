"""Convergence, legacy-solver, and finite-versus-steady checks for Figure 4."""

import json
import numpy as np
from scipy.interpolate import CubicSpline
from export_data import assemble, RESULTS
from finite_yoffe_fd import physical_parameters


def load(name):
    with np.load(RESULTS / name) as data:
        return dict(data)


def convergence(a, b, j=0):
    pa = a["peaks_T_over_D"][j]
    pb = b["peaks_T_over_D"][0 if len(b["y_over_L"]) == 1 else j]
    return {
        "component_peak_max_relative_change": float(np.max(abs(pa / pb - 1))),
        "peak_ratio_max_relative_change": float(np.max(abs((pa[0] / pa[1]) / (pb[0] / pb[1]) - 1))),
    }


def main():
    report = {
        "parameters": physical_parameters(),
        "method": "causal spectral finite-fault solution",
        "peak_definition": "Separate maxima of absolute vx and vy over 0<=t/T<=18; quadratic time refinement.",
        "speeds": {},
    }
    for speed in [0.6, 0.9]:
        data = assemble(speed)
        coarse = load(f"v{speed:.2f}_n128_t512_y0.10000000_test.npz")
        fine = load(f"v{speed:.2f}_n256_t512_y0.10000000_test.npz")
        finest = load(f"v{speed:.2f}_n512_t512_y0.10000000_check512.npz")
        entry = {
            "spatial_refinement_128_to_256": {
                str(y): convergence(coarse, fine, j) for j, y in enumerate(coarse["y_over_L"])
            },
            "spatial_refinement_256_to_512_at_y_over_L_0p1": convergence(fine, finest),
            "spatial_samples_by_y": list(
                zip(data["y_over_L"].tolist(), data["spatial_samples_by_height"].tolist())
            ),
            "max_initial_absolute_velocity_T_over_D": float(max(data["initial_absolute_velocity"])),
            "max_last_2T_to_full_peak_fraction": float(np.max(data["last_2T_peak_fraction"])),
            "interior_boundaries": [],
            "stations": [],
        }
        assert entry["max_last_2T_to_full_peak_fraction"] < 0.8
        # Spatial convergence is tested over every x sample, including endpoints.
        assert (
            entry["spatial_refinement_256_to_512_at_y_over_L_0p1"]["peak_ratio_max_relative_change"]
            < 0.01
        )
        if data["steady_boundary"] is not None:
            for x in [2.0, 4.0, 6.0, 7.0]:
                i = np.argmin(abs(data["x_over_vT"] - x))
                ratio = data["ratio"][:, i]
                ids = np.flatnonzero((ratio[:-1] > 1) & (ratio[1:] <= 1))
                assert len(ids) == 1
                j = ids[-1]
                y = np.exp(np.interp(1, [ratio[j + 1], ratio[j]], np.log(data["y_over_L"][[j + 1, j]])))
                entry["interior_boundaries"].append(
                    {
                        "x_over_vT": x,
                        "finite_boundary_y_over_L": float(y),
                        "relative_difference_from_steady": float(y / data["steady_boundary"] - 1),
                    }
                )
        entry["largest_startup_x_over_vT_with_ratio_above_unity"] = float(
            np.max(data["x_over_vT"][(np.max(data["ratio"], axis=0) > 1) & (data["x_over_vT"] < 2)])
        )
        for station in data["stations"]:
            station_check = {
                k: station[k] for k in ["name", "x_over_L", "y_over_L", "finite_ratio", "steady_ratio"]
            }
            spline_peaks = []
            for values in station["finite"]:
                spline = CubicSpline(station["theta"], values)
                roots = spline.derivative().roots(extrapolate=False)
                spline_peaks.append(float(np.max(abs(spline(np.r_[roots, station["theta"][[0, -1]]])))))
            station_check["quadratic_vs_cubic_peak_ratio_relative_difference"] = abs(
                station["finite_ratio"] / (spline_peaks[0] / spline_peaks[1]) - 1
            )
            assert station_check["quadratic_vs_cubic_peak_ratio_relative_difference"] < 0.001
            entry["stations"].append(station_check)
        # Reproduce the independently saved spectral histories and compare the
        # existing FD results at their original three distances and nine stations.
        legacy = np.load(RESULTS.parent / f"finite_yoffe_spectral_v{speed:.2f}_refined.npz")
        fd = np.load(RESULTS.parent / f"finite_yoffe_v{speed:.2f}_n160_boundary.npz")
        legacy_errors = []
        fd_ratio_errors = []
        for a, y in enumerate(legacy["y_over_L"] * data["L_over_vT"] ** -1):
            j = np.argmin(abs(data["y_over_L"] - y))
            assert np.isclose(data["y_over_L"][j], y)
            # Compare identical spatial resolutions for the implementation check.
            # The displayed map may select a higher-resolution row instead.
            if data["spatial_samples_by_height"][j] == 128:
                new = np.moveaxis(data["velocities_T_over_D"][j], 0, 1)
            else:
                matches = np.flatnonzero(np.isclose(coarse["y_over_L"], y))
                assert len(matches) == 1
                new = np.moveaxis(coarse["velocities_T_over_D"][matches[0]], 0, 1)
            reference = legacy["velocities_T_over_D"][a, ..., : len(data["t_over_T"])]
            scale = np.max(abs(reference), axis=-1)
            legacy_errors.append(float(np.max(abs(new - reference) / scale[..., None])))
            new_indices = [np.argmin(abs(data["x_over_vT"] - x)) for x in fd["station_x_over_L"]]
            fd_indices = [np.argmin(abs(fd["x_over_L"] - x)) for x in fd["station_x_over_L"]]
            fr = fd["peaks_T_over_D"][a, 0, fd_indices] / fd["peaks_T_over_D"][a, 1, fd_indices]
            sr = data["ratio"][j, new_indices]
            fd_ratio_errors.append(float(np.max(abs(fr / sr - 1))))
        entry["legacy_spectral_max_waveform_difference_over_peak"] = max(legacy_errors)
        entry["original_FD_max_peak_ratio_relative_difference"] = max(fd_ratio_errors)
        assert max(legacy_errors) < 1e-7
        report["speeds"][str(speed)] = entry
    (RESULTS / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
