"""Overlay physical, signed velocity histories, with no alignment, filtering or rescaling."""
import csv
import gzip
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
CASES = {h: np.load(HERE / f'ours_{h}m.npz') for h in (100, 50)}
STYLES = {100: dict(color='#ba5a15', ls='--', lw=1.15),
          50: dict(color='#0079a0', lw=1.05)}
# All four calculations cover this common time interval at both resolutions.
GRID = np.arange(1,1200) * 0.01
rows = []


def reference(spacing, station):
    path = HERE / f'fdmap_{spacing}m' / f'{station}.txt.gz'
    with gzip.open(path,'rt') as f:
        return np.loadtxt(line for line in f if not line.startswith(('#','t ')))


def arrival(time, rate):
    indices = np.flatnonzero(rate > 0.001)
    return time[indices[0]] if len(indices) else np.nan


def panel(ax, station, field, col, get_trace):
    refs = {h:reference(h,station) for h in (50,12.5)}
    r = refs[50]
    ax.plot(r[:,0],r[:,col], color='#282828', lw=2.2, label='SCEC FDMAP 50 m')
    for h,case in CASES.items():
        t, y = case['time'], get_trace(case)
        ax.plot(t,y,label=f'Our solver {h} m', **STYLES[h])
        for ref_h, r in refs.items():
            assert t[0]<=GRID[0] and t[-1]>=GRID[-1] and r[0,0]<=GRID[0] and r[-1,0]>=GRID[-1]
            u = np.interp(GRID,t,y)
            v = np.interp(GRID,r[:,0],r[:,col])
            peak, ref_peak = np.max(abs(y)), np.max(abs(r[:,col]))
            rows.append(dict(station=station,field=field,grid_m=h,reference_m=ref_h,
                peak_m_s=peak,reference_peak_m_s=ref_peak,peak_error_pct=100*(peak/ref_peak-1),
                relative_L2_pct=100*np.linalg.norm(u-v)/np.linalg.norm(v),
                correlation=np.corrcoef(u,v)[0,1],
                arrival_error_s=arrival(t,y)-arrival(r[:,0],r[:,col]) if field=='slip rate' else ''))
    ax.axhline(0,color='0.82',lw=0.6,zorder=0)
    ax.set_xlim(0,12)
    ax.spines[['top','right']].set_visible(False)


def finish(fig, axes, name, title):
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(title, x=0.07, y=0.99, ha='left', fontsize=14)
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5,0.94), ncol=3, frameon=False)
    fig.supxlabel('Time since nucleation (s)', fontsize=10)
    fig.tight_layout(rect=(0,0.025,1,0.87))
    fig.savefig(HERE / name)
    plt.close(fig)


fig, axes = plt.subplots(2,2,sharex=True,sharey=True,figsize=(9.3,6.0))
for i, code in enumerate(('-120','120')):
    for k, field in enumerate(('FP','FN')):
        ax=axes[i,k]
        station = f'body030st{code}dp075'
        panel(ax,station,field,(2,6)[k],lambda case:case['velocity'][i,k])
        ax.set_title(f'{field}  ·  x = {(-12,12)[i]:+} km', loc='left',fontsize=11)
        ax.set_ylabel('Velocity (m/s)')
finish(fig, axes, 'off_fault.pdf', 'TPV205-2D   |   Ground velocities 3 km from the fault')

fig, axes = plt.subplots(4,2,sharex=True,figsize=(9.3,9.0))
for i,x in enumerate(CASES[50]['x_on']):
    code = ('-' if x<0 else '') + f'{abs(x)//100:03d}'
    ax=axes.flat[i]
    panel(ax,f'faultst{code}dp075','slip rate',2,lambda case:case['rate'][:,i])
    ax.set_title(f'x = {x/1000:+g} km', loc='left', fontsize=10)
    ax.set_ylabel('Slip rate (m/s)')
axes.flat[-1].set_visible(False)
finish(fig, axes, 'on_fault.pdf', 'TPV205-2D   |   On-fault slip rates')
with (HERE/'metrics.csv').open('w') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
