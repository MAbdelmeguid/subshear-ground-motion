"""Fit a 3 s Yoffe pulse to the digitized NAR fault-parallel velocity.

The fit estimates smoothing time, amplitude, start time and baseline.
The extraction function can digitize the two NAR traces from the original vector PDF.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steady"))

import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution

from regularized_yoffe_example import slip_rate
from yoffe_boundary_scaling import acceleration_time

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "figures/figure_08/data"
CS, Y = 3320.0, 600.0


def extract(source_pdf):
    import pymupdf

    DATA.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(source_pdf)
    drawings = doc[2].get_drawings()
    # Exact axis ticks in PDF coordinates: -2,0,...14 s and -1,0,+1 m/s.
    ticks = np.array([drawings[i]["items"][0][1].x for i in range(5, 14)])
    x_scale, x_zero = np.polyfit(np.arange(-2, 15, 2), ticks, 1)
    assert np.max(abs(ticks - (x_zero + x_scale * np.arange(-2, 15, 2)))) < 0.002
    outputs = {}
    for component, nar_index, khmn_index, tick_indices in [
        ("FP", 20, 21, [17, 18, 19]),
        ("FN", 41, 42, [38, 39, 40]),
    ]:
        ticks_y = np.array([drawings[i]["items"][0][1].y for i in tick_indices])
        y_scale, y_zero = np.polyfit([-1, 0, 1], ticks_y, 1)
        for station, index in [("NAR", nar_index)]:
            items = drawings[index]["items"]
            assert all(item[0] == "l" for item in items)
            points = np.array(
                [(items[0][1].x, items[0][1].y)] + [(item[2].x, item[2].y) for item in items]
            )
            t, vel = (points[:, 0] - x_zero) / x_scale, (points[:, 1] - y_zero) / y_scale
            assert np.all(np.diff(t) > 0)
            np.savetxt(
                DATA / f"{station}_{component}_published.csv",
                np.c_[t, vel],
                delimiter=",",
                header="time_s,velocity_m_s",
                comments="",
            )
            outputs[f"{station}_{component}"] = {
                "points": len(t),
                "pdf_path_index": index,
                "peak_abs_m_s": float(max(abs(vel))),
                "peak_time_s": float(t[np.argmax(abs(vel))]),
            }
    metadata = {
        "source": "Rosakis et al. (2025), published vector PDF",
        "doi": "10.1038/s41561-025-01707-2",
        "figure": "2a",
        "pdf_page": 3,
        "method": "Vector polyline vertices transformed using the plotted axis tick coordinates.",
        "limitations": "Published, potentially simplified plotting paths; not original raw instrument samples. No additional filtering applied.",
        "station": "TK:NAR (black FP and FN curves)",
        "curves": outputs,
    }
    (DATA / "record_source.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def observed(t, station="NAR"):
    result = []
    for component in ["FP", "FN"]:
        data = np.loadtxt(DATA / f"{station}_{component}_published.csv", delimiter=",", skiprows=1)
        result.append(np.interp(t, data[:, 0], data[:, 1]))
    return np.array(result)


def direct_fit(tau_s=None, window=(6.3, 8.4), *, duration=None):
    """Descriptive Yoffe fit to the FP record; NOT inferred on-fault slip."""
    t = np.arange(*window, 0.02)
    data = observed(t)[0]
    min_extra, max_extra = 0.005, 4.0  # Bounds on T - 4*tau_s in seconds.
    bounds = []
    if tau_s is None:
        low, high = 0.01, 1.0
        if duration is not None:
            low = max(low, (duration - max_extra) / 4)
            high = min(high, (duration - min_extra) / 4)
            if low >= high:
                raise ValueError("Duration is outside the fitted pulse family.")
        bounds.append((np.log(low), np.log(high)))
    elif duration is not None and not min_extra <= duration - 4 * tau_s <= max_extra:
        raise ValueError("Fixed smoothing time and duration are outside the fitted pulse family.")
    if duration is None:
        bounds.append((np.log(min_extra), np.log(max_extra)))
    bounds.append((5.0, 7.5))

    def unpack(p):
        ts = tau_s if tau_s is not None else np.exp(p[0])
        T = duration if duration is not None else 4 * ts + np.exp(p[-2])
        return ts, T, p[-1]

    def project(p):
        ts, T, t0 = unpack(p)
        pred = slip_rate(t - t0, duration=T, tau_s=ts)
        pc = pred - pred.mean()
        dc = data - data.mean()
        amp = max(0.0, float(pc @ dc / (pc @ pc + 1e-30)))
        offset = data.mean() - amp * pred.mean()
        return np.mean((amp * pred + offset - data) ** 2), amp, offset

    result = differential_evolution(
        lambda p: project(p)[0], bounds, rng=42, maxiter=150, tol=1e-9, polish=True
    )
    ts, T, t0 = unpack(result.x)
    mse, amp, offset = project(result.x)
    return {
        "tau_s_s": ts,
        "T_s": T,
        "t0_s": t0,
        "amplitude": amp,
        "offset_m_s": offset,
        "fixed_duration_s": duration,
        "T_acc_s": T * acceleration_time(ts / T),
        "RMSE_m_s": np.sqrt(mse),
        "window_s": list(window),
        "fixed_tau_s_s": tau_s,
        "meaning": "Descriptive fit to ground FP velocity; tau_s is not an on-fault acceleration-time estimate.",
    }


if __name__ == "__main__":
    print(json.dumps(direct_fit(duration=3.0), indent=2))
