"""Source attribution and movie for the slowest Figure 6b run.

From this directory run
    python late_fp_movie.py /path/to/scratch /path/to/output
Allow 1 GB of scratch space. ffmpeg must be on PATH. Example thread setting for
Numba: NUMBA_NUM_THREADS=8. The named stages can also be run separately.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from run_case import CP, MU, NU, RHO, run, step_v, step_s, damp_all

HERE = Path(__file__).resolve().parent
R0 = 9*np.pi/(32*(1-NU))  # model length units, c_s = 1
CASES = json.loads((HERE/'cases.json').read_text())
PARAMS = CASES['scaled15']
DX = 1/PARAMS['n']
DT = PARAMS['cfl']*DX/CP
STATION = round(40*R0/DX)*DX
HEIGHT = 12.0
STAGES = ('capture', 'weakening', 'behind', 'old_patches', 'movie')


def receiver(vx, vy, i, j):
    return vx[i,j], 0.25*(vy[i-1,j-1]+vy[i,j-1]+vy[i-1,j]+vy[i,j])


def capture(work):
    p = dict(PARAMS, xseis=[STATION], ylines=[5., HEIGHT])
    nt = int(np.ceil(p['t_end']/DT))
    nx = round(2*(p['xmax']+p['wsp'])/DX)+1
    station_i = nx//2+round(STATION/DX)
    # Fault slip rates and receiver velocities at every native time step.
    source = np.lib.format.open_memmap(work/'slip.npy', mode='w+', dtype='float32', shape=(nt,nx))
    trace = np.empty((nt,2))
    frames = np.unique(np.rint(np.linspace(0, nt-1, 273)).astype(int))
    frame_set = set(frames)
    ix = np.arange(nx//2-1600,nx//2+1601,8)
    jy = np.arange(-448,449,8)
    fields = []
    def sample(it, t, vx, vy, slip, jf):
        source[it] = slip
        trace[it] = receiver(vx,vy,station_i,jf+round(HEIGHT/DX))
        if it in frame_set:
            j = jf+jy
            fp = vx[np.ix_(ix,j)]
            fn = 0.25*(vy[np.ix_(ix-1,j-1)]+vy[np.ix_(ix,j-1)]
                       +vy[np.ix_(ix-1,j)]+vy[np.ix_(ix,j)])
            fields.append(np.stack([fp.T,fn.T]).astype('float32'))
    result = run(**p, record_fields=sample)
    source.flush()
    x = result['x']; t = (np.arange(nt)+.5)*DT
    tr = result['trup'][station_i]
    valid = np.isfinite(result['residual_front'])
    R = STATION-np.interp(tr,result['t'][valid],result['residual_front'][valid])
    np.savez(work/'case.npz',x=x,y=result['y'],time=t,trace=trace,trup=result['trup'],tdc=result['tdc'],
             R=R,station_i=station_i,station=STATION)
    np.savez(work/'frames.npz',time=t[frames],x=x[ix],y=jy*DX,fields=np.array(fields),
             slip=source[np.ix_(frames,ix)],front=np.interp(t[frames],result['t'],result['front']))
    print('Recorded',len(frames),'field snapshots and',nt,'native time steps.',flush=True)


def ramp(age):
    u = np.clip(age/R0, 0., 1.)
    return u*u*(3.-2.*u)


def replay(work, group):
    """Propagate one part of the dynamic slip history in the same elastic domain.

    The complementary weakening/behind weights transfer slip rate over one
    R0/cs after each point reaches Dc. The independent old_patches replay
    retains slip after station passage at points that had already ruptured,
    with the same smooth transition at the two time cutoffs.
    """
    # In the elastic bulk a prescribed slip-rate jump determines the field.
    # The two opposite corrections enforce the jump while preserving the
    # mean velocity of the split nodes, just as a shear traction pair does.
    with np.load(work/'case.npz') as d:
        x,y,t,trup,tdc = (d[k] for k in ('x','y','time','trup','tdc'))
        i = int(d['station_i'])
    slip = np.load(work/'slip.npy',mmap_mode='r')
    jf = len(y)//2
    vx,vy,sxx,syy,szz,sxy = [np.zeros((len(x),len(y))) for _ in range(6)]
    vxm,sxxm,szzm,zero = [np.zeros_like(x) for _ in range(4)]
    wsp=PARAMS['wsp']
    def attenuation(coordinate, edge):
        return (-3*CP*np.log(1e-4)/(2*wsp))*np.maximum((np.abs(coordinate)-edge)/wsp,0.)**2
    damp=np.exp(-DT*(attenuation(x,PARAMS['xmax'])[:,None]+attenuation(y,PARAMS['ymax'])[None,:]))
    tdc=np.nan_to_num(tdc,nan=np.inf)
    tr_station=trup[i]
    old=ramp(tr_station-np.nan_to_num(trup,nan=np.inf))
    records=np.empty((len(t),2))
    for it,now in enumerate(t):
        if group == 'old_patches':
            weight=old*ramp(now-tr_station)
        else:
            weight=ramp(now-tdc)
            if group == 'weakening':
                weight=1.-weight
        target=weight*slip[it]
        step_v(vx,vy,vxm,sxx,syy,sxy,sxxm,zero,jf,DT/DX,DT/DX)
        correction=.5*(target-(vx[:,jf]-vxm))
        vx[:,jf]+=correction
        vxm-=correction
        step_s(vx,vy,vxm,sxx,syy,szz,sxy,sxxm,szzm,jf,DT/DX,DT/DX,RHO*CP**2-2*MU,MU)
        damp_all(vx,vy,sxx,syy,szz,sxy,damp)
        vxm *= damp[:,jf]
        sxxm *= damp[:,jf]
        szzm *= damp[:,jf]
        records[it]=receiver(vx,vy,i,jf+round(HEIGHT/DX))
    np.save(work/(group+'.npy'),records)
    print('Finished source replay:',group,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--stage',choices=STAGES)
    args=parser.parse_args()
    args.work.mkdir(exist_ok=True,parents=True)
    args.output.mkdir(exist_ok=True,parents=True)
    for stage in (STAGES if args.stage is None else [args.stage]):
        if stage=='capture':
            capture(args.work)
        elif stage=='movie':
            from render_late_fp import render
            render(args.work,args.output,R0,HEIGHT)
        else:
            replay(args.work,stage)


if __name__ == '__main__':
    main()
