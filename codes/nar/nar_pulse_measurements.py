"""Report the rise time, observed swing, and pulse-duration comparison for NAR."""

import json
import numpy as np
from scipy.optimize import brentq
from generate_data import (
    ACCELERATION_TIMES_S, CS_KM_S, DATA, DISTANCE_KM, NAR_DURATION_S,
    PUBLISHED_ARRIVAL_RATIO, SPEEDS,
)
from yoffe_boundary_scaling import acceleration_time
from yoffe_swing_ratio_map import pulse_extrema

time, fp = np.loadtxt(DATA / "NAR_FP_published.csv", delimiter=",", skiprows=1, unpack=True)
fn = np.loadtxt(DATA / "NAR_FN_published.csv", delimiter=",", skiprows=1, usecols=1)
# Vertices in the published trace have uneven spacing. Integrate piecewise linearly in time.
start, end = 6.3, 6.6
baseline_times = np.r_[start, time[(start < time) & (time < end)], end]
baseline = np.trapezoid(np.interp(baseline_times, time, fp), baseline_times) / (end - start)
peak_index = np.argmax(abs(fp))
t = np.r_[end, time[(time > end) & (time <= time[peak_index])]]
fraction = (np.interp(t, time, fp) - baseline) / (fp[peak_index] - baseline)
crossings = []
for target in (0.1, 0.9):
    i = np.flatnonzero((fraction[:-1] < target) & (fraction[1:] >= target))[0]
    crossings.append(float(np.interp(target, fraction[i : i + 2], t[i : i + 2])))
speed, t_acc = 0.60, 0.80
h = brentq(lambda h: NAR_DURATION_S * acceleration_time(h) - t_acc, 0.01, 0.4)
pulse = pulse_extrema(speed, DISTANCE_KM / (CS_KM_S * speed * NAR_DURATION_S), h)
ranges = np.subtract(pulse["maxima"], pulse["minima"])

# Keep the acceleration times, station distance and rupture speeds fixed as T varies.
max_swing_by_duration = {}
for duration in (NAR_DURATION_S, 6.0, 15.0):
    max_swing = 0.0
    for acceleration_s in ACCELERATION_TIMES_S:
        h = brentq(lambda h: duration * acceleration_time(h) - acceleration_s, 0.01, 0.4)
        for rupture_speed in SPEEDS:
            eta = DISTANCE_KM / (CS_KM_S * rupture_speed * duration)
            max_swing = max(max_swing, pulse_extrema(rupture_speed, eta, h)["swing_ratio"])
    max_swing_by_duration[duration] = max_swing

print(
    json.dumps(
        dict(
            baseline_window_s=[start, end],
            baseline_m_s=baseline,
            FP_crossings_10_90_s=crossings,
            FP_rise_time_s=crossings[1] - crossings[0],
            published_arrival_ratio=PUBLISHED_ARRIVAL_RATIO,
            digitized_record_swing_ratio=np.ptp(fp) / np.ptp(fn),
            max_model_swing_by_duration_s=max_swing_by_duration,
            model_v_over_cs=speed,
            model_T_acc_s=t_acc,
            model_T_s=NAR_DURATION_S,
            model_FP_FN_ranges=ranges.tolist(),
            model_full_swing_ratio=ranges[0] / ranges[1],
        ),
        indent=2,
    )
)
