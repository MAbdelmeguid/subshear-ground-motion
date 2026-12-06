# On the Admissibility of Supershear Inference from Ground Motion Records

This repository contains the simulation codes, case inputs, and data and plotting scripts for all eight figures in the paper.

**To plot a figure**, run the example below from this directory. Each figure folder can also be copied on its own. It contains `plot.py`, the data it reads, and the manuscript plot style. Run the script to write `figure.pdf` in that folder.

~~~sh
python -m pip install numpy matplotlib
python figures/figure_04/plot.py
~~~

The scripts use TeX Live or MacTeX for the original typesetting when available. 

**To recompute the data**, use Python 3.14 and install the model dependencies with `python -m pip install -r requirements.txt`. Run the command for the figure, then run its `plot.py` again.

| Figure | Calculation | Command from this directory |
|---|---|---|
| 1, 2, 3, 7 | Steady pulse fields, peak ratios, duration and swing | `python codes/steady/generate_data.py 1` (use the desired figure number) |
| 4 | Finite-fault spectral maps at both rupture speeds | `python codes/kinematic/run_case.py paper` |
| 5 | Six homogeneous and layered 3-D cases (plot in `figures/figure_06/`) | `python codes/three_dimensional/run_case.py paper` |
| 6 | Four dynamic ruptures and their steady comparisons (plot in `figures/figure_05/`) | `python codes/dynamic/run_case.py paper` |
| 8 | NAR peak and swing ratios | `python codes/nar/generate_data.py` |

Each simulation directory has a `cases.json` with the inputs for individual runs. For example, `python codes/dynamic/run_case.py scaled20` runs that case and saves the output under `codes/dynamic/results/`. The kinematic inputs include the independent finite-difference runs. The 3-D inputs include the grid and domain checks. The NAR directory includes the station-distance, pulse-rise-time and waveform-fit scripts.

For a movie of the slowest Figure 6b rupture and its outer receiver, run `python codes/dynamic/late_fp_movie.py scratch movie_output` with FFmpeg installed. The same command saves the separate contributions to the receiver record from slip during weakening and continued slip after the fault reaches residual strength.

Run `python codes/nar/station_offsets.py` to print the distances to the mapped rupture for the 15 stations discussed in the paper.

Run `python codes/nar/nar_pulse_measurements.py` to compare the swing over the digitized NAR record with the maximum modeled swing for 3, 6, and 15 s source pulses.

**Dynamic rupture benchmark.** The [SCEC/USGS TPV205-2D case](benchmarks/tpv205_2d/README.md) includes our 100 m and 50 m runs and the SCEC FDMAP reference records. Run `python benchmarks/tpv205_2d/compare.py` to reproduce the [FP and FN ground velocities](benchmarks/tpv205_2d/off_fault.pdf) and [on-fault slip rates](benchmarks/tpv205_2d/on_fault.pdf) from the included data. The case README gives the commands to rerun the simulations.
