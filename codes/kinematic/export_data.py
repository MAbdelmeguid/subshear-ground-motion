"""Assemble the peak map and the two displayed station records for each speed."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
FIGURE_DATA = HERE.parents[1] / "figures/figure_04/data"
sys.path.insert(0, str(HERE.parent / "steady"))
from figure_parameters import L_OVER_vT, vT_OVER_L
import pulse_family_boundaries as steady
from finite_yoffe_fd import window
from finite_yoffe_peak_map import Y

COLORS = ("#2d70b7", "#e36321")
RESULTS = HERE / "results" / "peak_maps"
STATIONS = (("Interior", 4.0, 0.3, "o"), ("Start-up", 0.25, 0.1 * vT_OVER_L, "s"))


def assemble(speed):
    paths = sorted(RESULTS.glob(f"v{speed:.2f}_n*_t512_y*.npz"))
    by_height = {}
    for path in paths:
        with np.load(path) as f:
            d = dict(f)
            for i, height in enumerate(d["y_over_L"]):
                if not np.any(Y == height):
                    continue
                if (
                    height not in by_height
                    or d["spatial_samples"] > by_height[height][0]["spatial_samples"]
                ):
                    by_height[height] = (d, i)
    assert np.array_equal(np.array(sorted(by_height)), Y), (len(by_height), len(Y))
    chunks = [by_height[height] for height in Y]
    result = {key: chunks[0][0][key] for key in chunks[0][0]}
    for key in [
        "y_over_L",
        "peaks_T_over_D",
        "peak_times_over_T",
        "velocities_T_over_D",
        "last_2T_peak_fraction",
        "initial_absolute_velocity",
    ]:
        result[key] = np.array([d[key][i] for d, i in chunks])
    result["spatial_samples_by_height"] = np.array([int(d["spatial_samples"]) for d, i in chunks])
    result["ratio"] = result["peaks_T_over_D"][:, 0] / result["peaks_T_over_D"][:, 1]
    baseline = [steady.peak_values(float(y * L_OVER_vT), speed, "yoffe") for y in Y]
    result["steady_ratio"] = np.array([p["ratio"] for p in baseline])
    result["steady_boundary"] = 0.5938268135247646 if speed == 0.6 else None
    if speed == 0.9:
        assert np.max(result["steady_ratio"]) < 1
    stations = []
    for name, x, y, marker in STATIONS:
        iy = int(np.argmin(abs(Y - y)))
        ix = int(np.argmin(abs(result["x_over_vT"] - x)))
        ih = int(np.argmin(abs(result["station_x_over_vT"] - x)))
        assert np.isclose(Y[iy], y)
        t = result["t_over_T"]
        finite = result["velocities_T_over_D"][iy, :, ih]
        theta = t - x
        # Infinite translating reference with the local final slip D*w_f(x).
        reference = window(x) * steady.velocity(-theta, y * L_OVER_vT, speed, "yoffe")
        peak_t = result["peak_times_over_T"][iy, :, ix]
        signed = [float(CubicSpline(t, finite[k])(peak_t[k])) for k in range(2)]
        assert np.all((peak_t - x > -0.3) & (peak_t - x < 1.25))
        stations.append(
            dict(
                name=name,
                x_over_vT=x,
                x_over_L=x * vT_OVER_L,
                y_over_L=y,
                marker=marker,
                theta=theta,
                finite=finite,
                reference=reference,
                peak_theta=peak_t - x,
                signed_peaks=signed,
                finite_ratio=float(result["ratio"][iy, ix]),
                steady_ratio=float(result["steady_ratio"][iy]),
            )
        )
    result["stations"] = stations
    return result


def main():
    FIGURE_DATA.mkdir(parents=True, exist_ok=True)
    for speed in (0.60, 0.90):
        case = assemble(speed)
        boundary = case["steady_boundary"]
        np.savez_compressed(
            FIGURE_DATA / f"map_{speed:.2f}.npz",
            x_over_L=case["x_over_L"],
            y_over_L=case["y_over_L"],
            ratio=case["ratio"],
            steady_boundary=np.nan if boundary is None else boundary,
        )
        stations = []
        for row in case["stations"]:
            filename = f"{row['name'].lower()}_{speed:.2f}.npz"
            waveform = {
                key: row[key] for key in ("theta", "finite", "reference", "peak_theta", "signed_peaks")
            }
            np.savez_compressed(FIGURE_DATA / filename, **waveform)
            stations.append({key: value for key, value in row.items() if key not in waveform})
            stations[-1]["waveform_file"] = filename
        (FIGURE_DATA / f"stations_{speed:.2f}.json").write_text(json.dumps(stations, indent=2) + "\n")


if __name__ == "__main__":
    main()
