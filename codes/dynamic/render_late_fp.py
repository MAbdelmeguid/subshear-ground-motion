"""Render the recorded dynamic fields and compare the prescribed-slip replays."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.lines import Line2D

FP = '#246399'
FN = '#bb5722'
WAKE = '#007968'
FRONT = '#714981'
INK = '#26333c'


def compare_sources(work, out, case, r0):
    t = case['time']
    total = case['trace']
    first, behind, old = [np.load(work/(name+'.npy')) for name in ('weakening','behind','old_patches')]
    closure = np.max(abs(total-first-behind),axis=0)/np.max(abs(total),axis=0)
    if max(closure) > 2e-5:
        raise ValueError(f'Source replays do not recover the receiver velocity: {closure}')
    i_fp,i_fn = np.argmax(abs(total),axis=0)
    k = int(case['station_i'])
    tr = case['trup'][k]
    data = np.column_stack(((t-tr)/r0, total, first, behind, old))
    np.savetxt(out/'figure6b_source_contributions.csv',data,fmt='%.8g',delimiter=',',comments='',
               header='time_from_tip_cs_over_R0,FP_dynamic,FN_dynamic,FP_weakening,FN_weakening,FP_after_Dc,FN_after_Dc,FP_old_patches_after_passage,FN_old_patches_after_passage')
    report = dict(R=float(case['R']), tip_time=float(tr), closure_fraction=closure.tolist())
    for name,row in [('FN_peak',i_fn),('FP_peak',i_fp)]:
        report[name] = dict(time=float(t[row]), time_relative=float((t[row]-tr)/r0),
            FP=float(total[row,0]), FN=float(total[row,1]), FP_after_Dc=float(behind[row,0]),
            FP_weakening=float(first[row,0]), FP_old_patches_after_passage=float(old[row,0]))
    print(json.dumps(report,indent=2), flush=True)


def make_movie(work,out,case,r0,height):
    with np.load(work/'frames.npz') as f:
        times,xx,yy,fields,slip = [f[k] for k in ('time','x','y','fields','slip')]
    x=xx/r0; y=yy/r0
    xgrid=case['x']
    jj=np.searchsorted(xgrid,xx)
    trup=case['trup']; tdc=case['tdc'][jj]
    tx=case['time']/r0; tr=case['trup'][int(case['station_i'])]/r0
    trace=case['trace']; station=float(case['station'])/r0
    behind_fp = np.load(work/'behind.npy')[:,0]
    indices=np.argmax(np.abs(trace),axis=0)
    frame_pts=np.searchsorted(case['time'],times)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':INK,'xtick.color':INK,
                         'ytick.color':INK,'text.color':INK,'axes.titlecolor':INK,'mathtext.fontset':'dejavusans'})
    fig=plt.figure(figsize=(12,6.4),facecolor='white')
    fig.text(.068,.95,'Particle velocity during a growing subshear rupture',fontsize=18,weight='semibold')
    fig.text(.068,.905,r'$v/c_s=0.56$    •    Figure 6b outer receiver at $x/R_0=40$, $y/R(x)=1.91$',fontsize=11)
    clock=fig.text(.947,.948,'',ha='right',fontsize=13)
    maps=[fig.add_axes((left,.55,.399,.254)) for left in (.067,.548)]
    legend_elements=[Line2D([],[],marker='D',mfc='#ffdd64',mec='#242424',ls='none',ms=7,label='Receiver'),
                     Line2D([],[],marker='>',mfc='white',mec='#252525',ls='none',ms=7,label='Rupture tip')]
    fig.legend(handles=legend_elements,loc='upper left',bbox_to_anchor=(.598,.876),fontsize=9,
               ncol=2,frameon=False,columnspacing=1.3,handlelength=1)
    images=[]; tips=[]
    halfx=(x[1]-x[0])/2; halfy=(y[1]-y[0])/2
    extent=(x[0]-halfx,x[-1]+halfx,y[0]-halfy,y[-1]+halfy)
    for ax,field,title in zip(maps,fields[0],['(a)   Fault-parallel velocity','(b)   Fault-normal velocity']):
        im=ax.imshow(field,extent=extent,origin='lower',vmin=-.42,vmax=.42,cmap='RdBu_r',
                     aspect='equal',interpolation='nearest')
        images.append(im)
        ax.axhline(0,color='#474747',lw=.5)
        ax.plot(station,height/r0,'D',mfc='#ffdd64',mec='#242424',ms=6,mew=1)
        left,=ax.plot([],[],'<',mfc='white',mec='#252525',ms=6)
        right,=ax.plot([],[],'>',mfc='white',mec='#252525',ms=6)
        tips.append((left,right))
        ax.set(xlabel=r'$x/R_0$',ylabel=r'$y/R_0$',xticks=[-80,-40,0,40,80],yticks=[-20,0,20])
        ax.set_title(title,loc='left',fontsize=12,weight='semibold',pad=8)
    cax=fig.add_axes((.075,.846,.155,.014))
    bar=fig.colorbar(images[0],cax=cax,orientation='horizontal',ticks=[-.4,0,.4])
    bar.ax.tick_params(labelsize=8,length=2,pad=1)
    fig.text(.242,.846,'Signed velocity (model units)',va='center',fontsize=9)
    sa=fig.add_axes((.067,.109,.399,.296)); wa=fig.add_axes((.548,.109,.399,.296))
    sa.set(xlim=extent[:2],ylim=(-.027,.97),xlabel=r'$x/R_0$',ylabel='Slip rate (model units)',
           xticks=[-80,-40,0,40,80],yticks=np.arange(0,1,.2))
    sa.set_title('(c)   Slip rate on the fault',loc='left',weight='semibold',fontsize=12,pad=8)
    sa.axvline(station,color='.55',ls=':',lw=.9)
    sa.axhline(0,color='.68',lw=.65)
    line_full,=sa.plot([],[],c=FRONT,lw=2,label='Weakening')
    line_wake,=sa.plot([],[],c=WAKE,lw=2.25,label=r'After slip reaches $D_c$')
    sa.legend(loc='upper right',frameon=False,fontsize=8,ncol=2,columnspacing=1.2)
    wa.set(xlim=(0,tx[-1]),ylim=(min(-.025,trace.min()-.008),trace.max()*1.30),
           xlabel=r'Time, $t c_s/R_0$',ylabel='Velocity (model units)')
    wa.set_title('(d)   Ground velocity at the receiver',loc='left',weight='semibold',fontsize=12,pad=8)
    wa.axhline(0,color='.68',lw=.65)
    wa.axvline(tr,color='.53',ls=':',lw=.9)
    wa.text(tr-1,.012,'Tip passes',fontsize=8,ha='right',color='.32',rotation=90)
    lines=[]; peak_mark=[]
    for j,(col,label) in enumerate([(FP,'FP'),(FN,'FN')]):
        line,=wa.plot([],[],c=col,lw=2,label=label)
        mark,=wa.plot([],[],'o',mec=col,mfc='white',ms=5,mew=1.3)
        lines.append(line); peak_mark.append(mark)
    behind_line, = wa.plot([], [], color=WAKE, ls='--', lw=1.7, label=r'FP from slip after $D_c$')
    wa.legend(loc='upper left',frameon=False,ncol=3,fontsize=8,columnspacing=1.2)
    cursor=wa.axvline(0,color='.3',lw=.8)
    def update(i):
        time=times[i]; k=frame_pts[i]
        clock.set_text(r'$t c_s/R_0 =$ '+f'{time/r0:.1f}')
        broken=xgrid[np.isfinite(trup)&(trup<=time)]
        for j,(im,(lt,rt)) in enumerate(zip(images,tips)):
            im.set_data(fields[i,j])
            lt.set_data([broken[0]/r0] if broken.size else [],[0] if broken.size else [])
            rt.set_data([broken[-1]/r0] if broken.size else [],[0] if broken.size else [])
        line_full.set_data(x,np.where((trup[jj]<=time),slip[i],np.nan))
        line_wake.set_data(x,np.where(tdc<=time,slip[i],np.nan))
        for j,line in enumerate(lines):
            line.set_data(tx[:k+1:3],trace[:k+1:3,j])
            done=k>=indices[j]
            peak_mark[j].set_data([tx[indices[j]]] if done else [],[trace[indices[j],j]] if done else [])
        behind_line.set_data(tx[:k+1:3],behind_fp[:k+1:3])
        cursor.set_xdata([time/r0]*2)
    # Preview at the absolute FP peak and a constant-rate animation of the full record.
    peak_frame=int(np.argmin(abs(times/r0-tx[indices[0]])))
    update(peak_frame)
    fig.savefig(out/'figure6b_rupture_preview.png',dpi=130,facecolor='white')
    movie=out/'figure6b_rupture_velocity.mp4'
    writer=FFMpegWriter(fps=12,codec='libx264',extra_args=['-crf','18','-pix_fmt','yuv420p','-movflags','+faststart'])
    with writer.saving(fig,str(movie),dpi=120):
        for i in range(len(times)):
            update(i)
            writer.grab_frame()
    plt.close(fig)


def render(work,out,r0,height):
    with np.load(work/'case.npz') as case:
        compare_sources(work,out,case,r0)
        make_movie(work,out,case,r0,height)
