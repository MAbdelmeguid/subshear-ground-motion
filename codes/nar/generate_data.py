"""Calculate the model curves and inset for Figure 8 from the digitized NAR records."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "figures/figure_08/data"
sys.path.insert(0, str(HERE.parent / "steady"))

from pulse_family_boundaries import velocity as steady_velocity
from steady_admissibility_table import NAR_DURATION_S
from yoffe_boundary_scaling import acceleration_time
from yoffe_swing_ratio_map import pulse_extrema

DISTANCE_KM = 0.60
CS_KM_S = 3.5
SPEEDS = np.linspace(0.2, 0.915, 144)
picks = json.loads((DATA / "arrival_picks.json").read_text())
PUBLISHED_ARRIVAL_RATIO = picks["published_arrival_ratio"]
ARRIVAL_GUIDES = picks["guides"]
ACCELERATION_TIMES_S = (0.50, 0.80, 0.94)


def model_ratios(speed, smoothing_fraction, refinement=1):
    eta = DISTANCE_KM / (CS_KM_S * speed * NAR_DURATION_S)
    result = pulse_extrema(speed, eta, smoothing_fraction, refinement=refinement)
    return result["peak_ratio"], result["swing_ratio"]


def main():
    absolute_peaks = []
    for component in ("FP", "FN"):
        values = np.loadtxt(DATA / f"NAR_{component}_published.csv", delimiter=",", skiprows=1)
        absolute_peaks.append(np.max(np.abs(values[:, 1])))
    observed_peak = absolute_peaks[0] / absolute_peaks[1]
    curves = []
    for t_acc in ACCELERATION_TIMES_S:
        h = brentq(lambda h: NAR_DURATION_S * acceleration_time(h) - t_acc, 0.01, 0.4)
        ratios = np.array([model_ratios(speed, h) for speed in SPEEDS])
        changes = np.flatnonzero(np.diff(np.sign(ratios[:, 0] - observed_peak)))
        roots = [
            brentq(lambda speed: model_ratios(speed, h)[0] - observed_peak, SPEEDS[i], SPEEDS[i + 1])
            for i in changes
        ]
        curves.append(
            dict(
                T_acc_s=t_acc,
                tau_s_s=h * NAR_DURATION_S,
                peak_ratio=ratios[:, 0].tolist(),
                swing_ratio=ratios[:, 1].tolist(),
                crossing_speeds_over_cs=roots,
            )
        )
        if t_acc == 0.80:
            speed = 0.60
            eta = DISTANCE_KM / (CS_KM_S * speed * NAR_DURATION_S)
            time = np.linspace(-0.7, 3.7, 750)
            example = dict(
                speed_over_cs=speed,
                T_acc_s=t_acc,
                time_over_T=time.tolist(),
                traces_T_over_D=steady_velocity(-time, eta, speed, "yoffe", tau_s_over_T=h).tolist(),
                extrema=pulse_extrema(speed, eta, h, refinement=2),
            )
            (DATA / "swing_example.json").write_text(json.dumps(example, allow_nan=False) + "\n")
    fp, fn = [abs(g[1][2] - g[0][2]) for g in (ARRIVAL_GUIDES["FP"], ARRIVAL_GUIDES["FN"])]
    report = dict(
        T_s=NAR_DURATION_S,
        distance_km=DISTANCE_KM,
        cs_km_s=CS_KM_S,
        v_over_cs=SPEEDS.tolist(),
        models=curves,
        observed_peak_ratio=float(observed_peak),
        published_arrival_ratio=PUBLISHED_ARRIVAL_RATIO,
        picked_FP_change_m_s=fp,
        picked_FN_change_m_s=fn,
    )
    (DATA / "models.json").write_text(json.dumps(report, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
