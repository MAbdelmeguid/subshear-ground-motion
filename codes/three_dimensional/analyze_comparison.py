"""Measure surface crossings and check resolution/boundaries without rerunning."""

import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent


def load(tag):
    with np.load(HERE / "results" / f"{tag}.npz") as f:
        data = {k: f[k] for k in f.files}
    data["metadata"] = json.loads(str(data["metadata"]))
    data["peaks"] = np.maximum(data["maxima"], -data["minima"])
    data["ratio"] = data["peaks"][:, 0] / data["peaks"][:, 1]
    return data


def crossings(y, ratio):
    use = y > 0
    y, ratio = y[use], ratio[use]
    interp = PchipInterpolator(np.log(y), ratio - 1)
    indices = np.flatnonzero((ratio[:-1] - 1) * (ratio[1:] - 1) < 0)
    return [
        dict(
            y_km=float(np.exp(brentq(interp, np.log(y[k]), np.log(y[k + 1])))),
            direction="downward" if ratio[k] > 1 else "upward",
        )
        for k in indices
    ]


def compare(base, control):
    y = base["y"]
    use = (y >= 0.1) & (y <= min(12.0, control["y"][-1]))
    other = np.array(
        [PchipInterpolator(control["y"], control["peaks"][0, j, 1])(y[use]) for j in range(2)]
    )
    p = base["peaks"][0, :, 1, use].T
    # NumPy's advanced indexing above puts the y dimension first.
    assert p.shape == other.shape
    component_change = abs(other / p - 1)
    ratio_change = abs((other[0] / other[1]) / (p[0] / p[1]) - 1)
    near = y[use] <= 1.0
    a = crossings(y, base["ratio"][0, 1])
    b = crossings(control["y"], control["ratio"][0, 1])
    return dict(
        comparison_distance_range_km=[float(y[use][0]), float(y[use][-1])],
        component_peak_max_relative_change=float(component_change.max()),
        component_peak_max_relative_change_by_component={
            "FP": float(component_change[0].max()),
            "FN": float(component_change[1].max()),
        },
        ratio_max_relative_change=float(ratio_change.max()),
        ratio_max_change_y_km=float(y[use][np.argmax(ratio_change)]),
        ratio_max_relative_change_within_1km=float(ratio_change[near].max()),
        component_peak_max_relative_change_within_1km=float(component_change[:, near].max()),
        base_crossings=a,
        control_crossings=b,
        first_crossing_relative_change=(b[0]["y_km"] / a[0]["y_km"] - 1) if a and b else None,
    )


def main():
    report = dict(cases={}, verification={}, successive_domain_checks={}, third_box_cases={})
    for medium in ["homogeneous", "layered"]:
        for suffix in ["04", "08", "25"]:
            tag = f"{medium}_{suffix}"
            d = load(tag)
            p = d["metadata"]
            stations = []
            for i, x in enumerate(d["x"]):
                roots = crossings(d["y"], d["ratio"][0, i])
                stations.append(dict(x_km=float(x), surface_crossings=roots))
            hist = d["histories"][0, :, 1]
            t = d["t"]
            tail = np.max(abs(hist[..., t > t[-1] - 5]), axis=-1) / d["peaks"][0, :, 1]
            report["cases"][tag] = dict(
                parameters=p,
                stations=stations,
                surface_crossings=stations[1]["surface_crossings"],
                middepth_crossings=crossings(d["y"], d["ratio"][1, 1]),
                max_last_5s_to_peak=float(tail.max()),
                latest_peak_time=float(d["peak_times"][0, :, 1].max()),
            )
            assert p["source_integral"] > 0.999999
            assert d["peak_times"][0, :, 1].max() < p["end_time"] - 10
        base = load(f"{medium}_04")
        for name in ["refined", "expanded", "expanded2"]:
            tag = f"{medium}_04_{name}"
            if (HERE / "results" / f"{tag}.npz").exists():
                report["verification"][tag] = compare(base, load(tag))
        if (HERE / "results" / f"{medium}_04_expanded2.npz").exists():
            previous = load(f"{medium}_04_expanded")
            current = load(f"{medium}_04_expanded2")
            # This enlargement moves the boundaries without changing the
            # source, grid spacing, material, sponge profile, or record length.
            fixed = [
                "tau_s",
                "T",
                "D",
                "v",
                "cs",
                "cp",
                "rho",
                "layer_cs",
                "layer_depth",
                "transition",
                "layered",
                "fault_length",
                "fault_depth",
                "taper_x",
                "taper_z",
                "dx",
                "dz",
                "dy0",
                "growth",
                "dymax",
                "sponge",
                "dt",
                "end_time",
                "nt",
                "source_integral",
            ]
            assert all(previous["metadata"][key] == current["metadata"][key] for key in fixed)
            assert np.array_equal(previous["x"], current["x"])
            assert np.array_equal(previous["z"], current["z"])
            assert np.array_equal(previous["t"], current["t"])
            assert np.array_equal(previous["y"], current["y"][: len(previous["y"])])
            check = compare(previous, current)
            check["previous_parameters"] = previous["metadata"]
            check["current_parameters"] = current["metadata"]
            check["fixed_parameters_verified"] = fixed
            q = (current["y"] >= 0.1) & (current["y"] <= 12.0)
            check["latest_peak_time_in_comparison_range"] = float(
                current["peak_times"][0, :, 1, q].max()
            )
            assert np.isfinite(current["peaks"]).all()
            report["successive_domain_checks"][medium] = check
        for suffix in ["04", "08", "25"]:
            tag = f"{medium}_{suffix}_expanded2"
            if not (HERE / "results" / f"{tag}.npz").exists():
                continue
            d = load(tag)
            p = d["metadata"]
            q = (d["y"] >= 0.1) & (d["y"] <= 12.0)
            assert np.isfinite(d["ratio"][0, 1, q]).all()
            roots = crossings(d["y"], d["ratio"][0, 1])
            report["third_box_cases"][tag] = dict(
                parameters=p,
                displayed_surface_crossings=[
                    r for r in roots if d["y"][q][0] <= r["y_km"] <= d["y"][q][-1]
                ],
                all_surface_crossings=roots,
                displayed_y_range_km=[float(d["y"][q][0]), float(d["y"][q][-1])],
                latest_peak_time_displayed=float(d["peak_times"][0, :, 1, q].max()),
            )
    (HERE / "results" / "comparison_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for tag, d in report["cases"].items():
        print(tag, "surface", d["surface_crossings"], "mid-depth", d["middepth_crossings"])
    print(json.dumps(report["verification"], indent=2))
    for medium, check in report["successive_domain_checks"].items():
        print(
            medium,
            "expanded to expanded2:",
            json.dumps(
                {
                    k: v
                    for k, v in check.items()
                    if k
                    not in ["previous_parameters", "current_parameters", "fixed_parameters_verified"]
                },
                indent=2,
            ),
        )
    return report


if __name__ == "__main__":
    main()
