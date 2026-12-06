"""Extract the surface profiles at x = 40 km and their unity crossings for Figure 6."""

import json
from pathlib import Path
from analyze_comparison import load, crossings

DATA = Path(__file__).resolve().parents[2] / "figures/figure_06/data"


def main():
    cases = {}
    for medium in ("homogeneous", "layered"):
        for suffix in ("04", "08", "25"):
            case = f"{medium}_{suffix}"
            model = load(case + "_expanded2")
            y = model["y"]
            assert model["x"][1] == 40 and model["z"][0] == 0
            ratio = model["ratio"][0, 1]
            cases[case] = {
                "y_km": y.tolist(),
                "peak_ratio": ratio.tolist(),
                "crossings": crossings(y, ratio),
            }
    source = {
        key: model["metadata"][key]
        for key in ("fault_length", "fault_depth", "D", "taper_x", "taper_z")
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "surface.json").write_text(
        json.dumps({"source": source, "cases": cases}, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
