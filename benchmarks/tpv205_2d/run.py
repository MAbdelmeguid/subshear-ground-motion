"""Run SCEC TPV205-2D with the manuscript solver and save station records in SI units."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'codes' / 'dynamic'))
from run_case import run

VS, VP, RHO = 3464., 6000., 2670.
FS, FD, DC = 0.677, 0.525, 0.40
STRESS = 120.0 * (FS - FD)  # MPa
LENGTH = RHO * VS**2 * DC / (STRESS * 1e6)
TIME = LENGTH / VS
VELOCITY = DC / TIME
STATIONS = np.array([-12000, -7500, -4500, 0, 4500, 7500, 12000])


def prestress(x, dx):
    """Average the specified piecewise-constant traction over each fault node's cell."""
    center = x * LENGTH
    width = dx * LENGTH
    stress = np.full_like(x, 70.)
    for left, right, value in [(-9000, -6000, 78.), (-1500, 1500, 81.6), (6000, 9000, 62.)]:
        overlap = np.minimum(center + width/2, right) - np.maximum(center - width/2, left)
        stress += (value - 70.) * np.maximum(overlap, 0.) / width
    return stress / STRESS


def simulate(spacing):
    r = run(n=LENGTH/spacing, cp=VP/VS, fs=FS, fd=FD, S=(120*FS-70)/(70-120*FD),
            xmax=44000/LENGTH, ymax=39000/LENGTH, wsp=2000/LENGTH, t_end=12/TIME,
            fault_half_length=15000/LENGTH, initial_shear=prestress, nucleation='overstress',
            xseis=[-12000/LENGTH,12000/LENGTH], ylines=[3000/LENGTH], nsave=1)
    nodes = np.rint(STATIONS/spacing).astype(int) + len(r['x'])//2
    np.savez_compressed(HERE / f'ours_{spacing}m.npz', time=r['t']*TIME,
                        velocity=r['seis'][0]*VELOCITY, x_on=STATIONS,
                        rate=r['V'][:,nodes]*VELOCITY, spacing=spacing)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spacing', choices=[100,50], type=int)
    simulate(parser.parse_args().spacing)
