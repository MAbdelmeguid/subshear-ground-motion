"""Measurements from spontaneous FD solutions; all maxima are separate in time."""

from pathlib import Path
import json
import numpy as np
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "tpv24"


def load(tag, n=16, results_dir=None):
    """Use the adopted TPV24 dataset unless an archive is explicitly requested."""
    directory = RESULTS if results_dir is None else Path(results_dir)
    with np.load(directory / f"{tag}_n{n}.npz") as f:
        return dict(f)


def speed_curve(d):
    sel = (d["x"] > 5.5) & np.isfinite(d["trup"])
    x, t = d["x"][sel], d["trup"][sel]
    # Local polynomial fit to onset times suppresses time-step quantization.
    width = 2 * round(1.5 / float(d["dx"])) + 1
    grad = savgol_filter(t, width, 2, deriv=1, delta=float(d["dx"]))
    return x, 1 / grad


def mean_speed(d, bounds=(30, 60)):
    q = (d["x"] >= bounds[0]) & (d["x"] <= bounds[1]) & np.isfinite(d["trup"])
    return float(1 / np.polyfit(d["x"][q], d["trup"][q], 1)[0])


def zone_width(d, station):
    tr = float(np.interp(station, d["x"], d["trup"]))
    q = np.isfinite(d["residual_front"])
    rear = np.interp(tr, d["t"][q], d["residual_front"][q])
    return float(station - rear)


def ratio_profile(d, station):
    ix = np.argmin(abs(d["x"] - station))
    q = d["ylines"] > 0
    return d["ylines"][q], d["pk"][q, 0, ix] / d["pk"][q, 1, ix]


def summarize(d):
    upper = min(60.0, float(d["front"][-1]) - 3.0)
    bounds = (30.0, upper) if upper > 35 else (20.0, upper)
    report = dict(
        mean_speed=mean_speed(d, bounds),
        speed_fit_interval=bounds,
        n=int(d["n"]),
        dt=float(d["dt"]),
        t_end=float(d["t_last"]),
        max_final_fault_normal_stress_change=float(abs(d["syy_fault"]).max()),
    )
    stations = []
    for station in [20.0, 30.0, 45.0, 60.0]:
        if station > upper:
            continue
        y, ratio = ratio_profile(d, station)
        R = zone_width(d, station)
        inside = y <= 0.1 * station
        change = np.flatnonzero((ratio[:-1] > 1) & (ratio[1:] <= 1) & inside[1:])
        boundary = None
        if len(change):
            i = change[0]
            boundary = float(np.exp(np.interp(1.0, ratio[i : i + 2][::-1], np.log(y[i : i + 2])[::-1])))
        stations.append(
            dict(
                x=station,
                R=R,
                R_over_x=R / station,
                process_zone_cells=R / float(d["dx"]),
                y_star=boundary,
                peak_ratios={str(h): float(np.interp(h, y, ratio)) for h in [0.25, 1.0, 4.0]},
            )
        )
    report["stations"] = stations
    return report


def main():
    cases = {
        tag: summarize(load(tag, n))
        for tag, n in [("scaled15", 16), ("scaled20", 16), ("scaled30", 16), ("uniform", 32)]
    }
    (RESULTS / "measurements.json").write_text(json.dumps(cases, indent=2) + "\n")
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
