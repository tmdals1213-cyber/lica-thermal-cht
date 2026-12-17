"""Plot computed native SST transient fields; no illustrative particle paths."""
from pathlib import Path
import argparse,json,os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dynamics-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=json.loads((a.dynamics_run/'status.json').read_text())
    if not report.get('passed'):raise ValueError('Use a passed native transient verification run')
    case=a.dynamics_run/'dt2';cfg=json.loads((case/'case.json').read_text());nx,ny,nz=cfg['shape']
    data=np.loadtxt(case/'open_sst_fields.csv',delimiter=',',skiprows=1).reshape(nx,ny,nz,11,order='F').mean(axis=2)
    lines=(case/'grid.dat').read_text().splitlines();ex=np.fromstring(lines[2],sep=' ')*.02;ey=np.fromstring(lines[3],sep=' ')*.02
    raw=(case/'open_sst_checkpoint.bin').read_bytes();time=float(np.frombuffer(raw,dtype='<f8',count=1,offset=128)[0])*.1
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.5),constrained_layout=True)
    for ax,column,title,label,cmap in zip(axes,(3,8,6),('Streamwise velocity','Turbulent kinetic energy','Modified pressure'),('u [m/s]','k [m²/s²]','p + 2ρk/3 [Pa]'),('viridis','magma','cividis')):
        m=ax.pcolormesh(ex*1000,ey*1000,data[:,:,column].T,shading='flat',cmap=cmap,rasterized=True)
        ax.set(xlabel='x [mm]',ylabel='y [mm]',title=title,aspect='equal');fig.colorbar(m,ax=ax,location='bottom',label=label,shrink=.9,pad=.08)
    fig.suptitle(f'Native LICA + SST-2003m: computed transient at t = {time*1000:g} ms\n{nx} × {ny} × {nz} cells; spanwise average; fixed inlet and pressure outlet',fontsize=12)
    a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170);plt.close(fig)
    print(json.dumps({'image':str(a.output),'field_source':str(case/'open_sst_fields.csv'),'time_s':time,
                      'scope':'Actual native transient fields; no arbitrary-geometry or developing-entrance validation claim'}))


if __name__=='__main__':main()
