"""Calculate the steady fields and profiles used by one manuscript figure."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import brentq

import pulse_family_boundaries as family
import regularized_yoffe_example as yoffe
import regularized_yoffe_smoothing_comparison as peak_map
import singular_crack_extent as crack
import yoffe_boundary_scaling as scaling
import yoffe_pulse_distance_profiles as profiles
import yoffe_swing_ratio_map as swing
from figure_parameters import ACCELERATION_FACTOR, T_SECONDS, TAU_S_SECONDS, vT_OVER_L

HERE = Path(__file__).resolve().parent
FIGURES = HERE.parents[1] / "figures"


def fields(out):
    x = np.linspace(-1.9, 0.9, 901)
    y = (np.arange(400) + 0.5) * (0.8 / 400)
    profile_x = np.linspace(-1.9, 0.9, 1801)
    sections = [0.4, 15.0]
    speeds = [0.6, 0.9]
    maps, traces = [], []
    for speed in speeds:
        fp, fn = family.velocity(x[None, :], y[:, None], speed, "yoffe")
        maps.append([np.concatenate([-fp[::-1], fp]), np.concatenate([fn[::-1], fn])])
        traces.append(
            [family.velocity(profile_x, distance / vT_OVER_L, speed, "yoffe") for distance in sections]
        )
    np.savez_compressed(
        out / "velocity.npz",
        x_over_vT=x,
        y_over_vT=np.r_[-y[::-1], y],
        profile_x_over_vT=profile_x,
        vT_over_L=vT_OVER_L,
        sections_over_L=sections,
        speed_over_cs=speeds,
        fields=maps,
        profiles=traces,
    )


def pulse_families(out):
    shutil.copyfile(peak_map.DATA, out / "peak_map.npz")
    boundaries = json.loads(family.DATA.read_text())
    boundaries["crack_crossover_v_over_cs"] = crack.crossover_speed()
    (out / "boundaries.json").write_text(json.dumps(boundaries, indent=2) + "\n")
    time = np.linspace(0, T_SECONDS, 1501)
    q = np.linspace(0, 1, 2001)
    rate = yoffe.slip_rate(time, duration=T_SECONDS, tau_s=TAU_S_SECONDS)
    shapes = {name: family.profile(q, name) for name in family.FAMILIES}
    np.savez_compressed(
        out / "pulse_shapes.npz",
        time_s=time,
        time_over_T=q,
        slip_rate_T_over_D=T_SECONDS * rate,
        **shapes,
    )


def duration_sweep(out):
    shutil.copyfile(profiles.DATA, out / "profiles.json")
    speed = json.loads(profiles.DATA.read_text())["parameters"]["speed_over_cs"]
    durations = np.geomspace(1.5, T_SECONDS, 25)
    crossings = []
    for duration in durations:
        h = TAU_S_SECONDS / duration

        def residual(distance_over_L):
            eta = distance_over_L * ACCELERATION_FACTOR * h
            return family.peak_values(eta, speed, "yoffe", tau_s_over_T=h)["ratio"] - 1

        crossings.append(brentq(residual, 0.1, 1.5))
    np.savez_compressed(
        out / "duration_sweep.npz",
        duration_s=durations,
        crossing_over_L=crossings,
        singular_crack_ratio=crack.ratio(speed),
    )


def swings(out):
    shutil.copyfile(swing.DATA, out / "swing_map.npz")
    boundary = json.loads(family.DATA.read_text())
    (out / "yoffe_boundary.json").write_text(
        json.dumps({"branches": boundary["curves"]["yoffe"], "L_over_vT": 1 / vT_OVER_L}) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=int, choices=[1, 2, 3, 7])
    args = parser.parse_args()
    out = FIGURES / f"figure_{args.figure:02}" / "data"
    out.mkdir(parents=True, exist_ok=True)
    family.DATA.parent.mkdir(parents=True, exist_ok=True)
    if args.figure in (2, 7):
        family.compute()
        peak_map.compute()
    if args.figure == 3:
        scaling.compute()
        profiles.compute()
    if args.figure == 7:
        swing.compute()
    {1: fields, 2: pulse_families, 3: duration_sweep, 7: swings}[args.figure](out)


if __name__ == "__main__":
    main()
