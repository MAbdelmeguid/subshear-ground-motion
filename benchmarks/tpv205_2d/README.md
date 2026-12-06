# SCEC/USGS TPV205-2D

Open **off_fault.pdf** for signed FP and FN ground velocities at the two stations 3 km from the fault. All panels use the same amplitude scale. **on_fault.pdf** shows the slip rates at all seven on-fault stations. Both figures overlay our 100 m and 50 m results on Eric Dunham’s 50 m FDMAP submission. The station headers, original time samples and signed amplitudes are preserved in the compressed reference tables.

## Run

Use Python with NumPy, Numba and Matplotlib. From this directory run

```sh
export NUMBA_NUM_THREADS=5
python run.py 100
python run.py 50
python compare.py
```

The reference tables are included. To retrieve them again, run `python fetch_reference.py`. The script reads the public SCEC comparison tool for TPV205-2D, submissions `dunham3.2` (50 m) and `dunham3.4` (12.5 m). Benchmark definitions are in the [2-D specification, part 3](https://strike.scec.org/cvws/download/TPV205_210_Description_v4.pdf) and the [TPV5 material and stress specification](https://strike.scec.org/cvws/download/TPV5_forwebsite.pdf). See the [station conventions](https://strike.scec.org/cvws/download/uploadTPV5_v2.pdf) and [SCEC/USGS verification project](https://strike.scec.org/cvws/).

## Model and comparison

The driver calls the paper’s split-node solver in `../../codes/dynamic/run_case.py`. The benchmark uses the SCEC elastic constants, constant critical slip distance of 0.4 m, prescribed initial shear stress patches and spontaneous overstress nucleation. We cell-average prestress at patch edges and keep nodes at and beyond ±15 km locked. At 100 and 50 m, the time steps are 0.0075 and 0.00375 s. The absorbing layers start at 44 km along strike and 39 km normal to the fault. Each simulation runs for 12 s. The far-side receivers sample positive fault-normal distance, with positive FP along increasing strike and positive FN away from the fault. The plotted SCEC columns are h-vel and n-vel.

`metrics.csv` reports errors against both references. Waveform error is the L2 norm of the difference divided by the reference L2 norm. For this and the correlation we linearly interpolate both signed traces to a common 0.01 s grid from 0.01 to 11.99 s. There are no fitted time shifts, amplitude adjustments or filters. Peak errors use native-sample absolute maxima. On-fault arrival is the first sampled slip rate above 0.001 m/s. The saved simulation files contain times in seconds and velocities and slip rates in m/s.

For the 50 m run, off-fault waveform errors against 50 m FDMAP are 3.5–4.7%, versus 4.9–8.8% on the 100 m grid. All four decrease on refinement. On-fault slip rates show more short-period oscillation. The largest 50 m peak slip-rate difference is +15.2% at +7.5 km. This is a check of the elastic solver and constant critical slip distance case. The manuscript’s imposed nucleation history and distance-dependent fracture energy are separate model choices.
