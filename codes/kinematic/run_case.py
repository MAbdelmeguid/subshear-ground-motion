"""Run one finite-difference, spectral record or Figure 4 map case."""

import argparse
import json
from pathlib import Path

from finite_yoffe_fd import run as finite_difference
from finite_yoffe_spectral import run as spectral_record
from finite_yoffe_peak_map import group, run


def peak_map(
    speed, spatial_samples, near_field_samples, closest_samples, time_samples, time_period, damping
):
    for samples, flags in [
        (spatial_samples, {}),
        (spatial_samples, {"test": True}),
        (near_field_samples, {"near_field": True}),
        (near_field_samples, {"test": True}),
    ]:
        run(
            samples,
            time_samples,
            workers=1,
            speeds=[speed],
            period=time_period,
            damping=damping,
            **flags,
        )
    group(
        speed,
        [0.1],
        spatial_samples=closest_samples,
        time_samples=time_samples,
        period=time_period,
        damping=damping,
        tag="_check512",
    )


def main():
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["paper", *cases])
    name = parser.parse_args().case
    methods = {
        "peak_map": peak_map,
        "finite_difference": finite_difference,
        "spectral_record": spectral_record,
    }
    for tag in ["map_0.60", "map_0.90"] if name == "paper" else [name]:
        case = cases[tag]
        methods[case["method"]](**case["inputs"])
    if name == "paper":
        from export_data import main as export

        export()


if __name__ == "__main__":
    main()
