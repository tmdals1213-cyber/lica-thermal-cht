"""Show computed entrance development, with units and prescribed/reference labels."""
from pathlib import Path
import argparse,json,os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cfg=json.loads((a.case/'case.json').read_text());result=json.loads((a.case/'result.json').read_text())
    if not result.get('passed'):raise ValueError('Plot an accepted single-case check, with remaining refinement explicitly separate')
    if cfg.get('analysis_mode','steady')!='steady':raise ValueError('This development-length plot requires a steady case')
    nx,ny,nz=cfg['shape'];h=cfg['height_m'];bulk=cfg['bulk_velocity_m_s']
    field=np.loadtxt(a.case/'flow.csv',delimiter=',',skiprows=1).reshape(nx,ny,nz,7,order='F').mean(axis=2)
    x=field[:,0,0]/h;y=field[0,:,1]/h;u=field[:,:,3]/bulk
    lines=(a.case/'grid.dat').read_text().splitlines();ex=np.fromstring(lines[2],sep=' ')*.02/h;ey=np.fromstring(lines[3],sep=' ')*.02/h
    sections=np.loadtxt(a.case/'entrance_sections.csv',delimiter=',',skiprows=1)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2),constrained_layout=True)
    panel=axes[0].pcolormesh(ex,ey,u.T,shading='flat',cmap='viridis',vmin=0,vmax=1.5)
    axes[0].set(xlim=(0,5),xlabel='x / H',ylabel='y / H',title='Computed velocity near inlet')
    fig.colorbar(panel,ax=axes[0],location='bottom',label='u / inlet bulk velocity',pad=.12)
    axes[1].plot(np.ones(ny),y,':',color='.6',label='inlet: prescribed')
    for station in (.5,1.,2.,4.):
        i=int(np.argmin(abs(x-station)));axes[1].plot(u[i],y,label=f'x/H = {x[i]:.2f}')
    eta=np.linspace(0,1,201);axes[1].plot(6*eta*(1-eta),eta,'--',color='black',lw=1.2,label='developed: analytic')
    axes[1].set(xlabel='u / inlet bulk velocity',ylabel='y / H',title='Computed velocity profiles',xlim=(0,1.6));axes[1].legend(fontsize=8,loc='best')
    axes[2].plot(sections[:,1],sections[:,2],label='computed centerline',color='#315bb5')
    for fraction,color in ((.98,'#b26312'),(.99,'#517b3c')):
        level=1.5*fraction;length=result[f'L{round(100*fraction)}_m']/h
        axes[2].axhline(level,color=color,ls='--',lw=1,label=f'{fraction:.0%} of developed centerline')
        axes[2].plot(length,level,'o',color=color,ms=4)
    axes[2].set(xlim=(0,10),ylim=(.95,1.52),xlabel='x / H',ylabel='centerline U / inlet bulk velocity',title='Development length');axes[2].legend(fontsize=8,loc='lower right')
    fig.suptitle(f'Native LICA: laminar channel entry, Re_H = {cfg["Re_H"]:g}\n{nx} x {ny} x {nz} cells; single-grid result; refinement pending',fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170);plt.close(fig)
    print(json.dumps({'image':str(a.output),'source':str(a.case),'complete_entrance_gate':False}))


if __name__=='__main__':main()
