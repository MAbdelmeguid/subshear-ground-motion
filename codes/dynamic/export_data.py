"""Extract the rupture fronts, receiver peaks and both steady curves for Figure 6."""

from pathlib import Path
import json

from analyze_scaled import RESULTS, load, mean_speed, ratio_profile, speed_curve, zone_width

DATA = Path(__file__).resolve().parents[2] / "figures/figure_05/data"


def front(model):
    distance, speed = speed_curve(model)
    return {"x_over_ell0": distance.tolist(), "speed_over_cs": speed.tolist()}


def main():
    steady = json.loads((RESULTS / "steady_pulse_reference.json").read_text())["cases"]
    measured = json.loads((RESULTS / "measured_profile_reference.json").read_text())["cases"]
    cases = []
    for tag, reference, reconstruction in zip(["scaled15", "scaled20", "scaled30"], steady, measured):
        model = load(tag)
        station = reconstruction["x_over_ell0"]
        assert reconstruction["tag"] == tag and station in model["x"]
        y, ratio = ratio_profile(model, station)
        cases.append(
            dict(
                front(model),
                case=tag,
                mean_speed_over_cs=mean_speed(model),
                x0=float(model["x0"]),
                R_over_ell0=zone_width(model, station),
                receiver_y_over_ell0=y.tolist(),
                receiver_peak_ratio=ratio.tolist(),
                steady=reference,
                measured=reconstruction,
            )
        )
    data = {"scaled": cases, "uniform": front(load("uniform", 32))}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "profiles.json").write_text(json.dumps(data, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
