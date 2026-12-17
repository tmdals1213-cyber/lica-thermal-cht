"""Dimensional, explicitly instantaneous contours from saved native fan fields."""
from pathlib import Path
import os,sys,argparse,json
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lica_thermal.fan_system import read_snapshot,analytic_fluid_mask


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--field',type=Path,required=True);a=p.parse_args()
    spec,edges,faces,pressure,nut,window=read_snapshot(a.run,a.field)
    time=window['snapshot_time_s'];fluid=analytic_fluid_mask(spec,edges,time)
    velocity=[.5*(v.take(range(v.shape[i]-1),axis=i)+v.take(range(1,v.shape[i]),axis=i)) for i,v in enumerate(faces)]
    speed=np.sqrt(sum(v*v for v in velocity));centres=[.5*(e[:-1]+e[1:])*1000 for e in edges]
    k=int(np.argmin(abs(centres[2])));x,y=np.meshgrid(centres[0],centres[1],indexing='ij')
    fig,axes=plt.subplots(2,1,figsize=(12,7.2),layout='constrained')
    for ax,values,cmap,title,unit in zip(axes,[speed,pressure],['viridis','RdBu_r'],['Computed speed and in-plane velocity','Computed pressure relative to ambient'],['Speed [m/s]','Pressure [Pa]']):
        data=np.ma.array(values[:,:,k].T,mask=~fluid[:,:,k].T)
        vmax=float(np.max(abs(data)))
        kwargs={'vmin':-vmax,'vmax':vmax} if unit=='Pressure [Pa]' else {'vmin':0,'vmax':vmax}
        im=ax.pcolormesh(edges[0]*1000,edges[1]*1000,data,cmap=cmap,shading='flat',**kwargs)
        fig.colorbar(im,ax=ax,label=unit,pad=.02,shrink=.85)
        ax.contourf(x.T,y.T,(~fluid[:,:,k]).T,levels=[.5,1.5],colors=['#a6adb4'])
        ax.set(xlabel='x [mm]',ylabel='y [mm]',title=title,aspect='equal')
    qmask=fluid[::2,::2,k];ux=np.where(qmask,velocity[0][::2,::2,k],np.nan);vy=np.where(qmask,velocity[1][::2,::2,k],np.nan)
    maxv=float(np.max(speed[fluid]));key=max(.01,float(f'{maxv/2:.1g}'))
    q=axes[0].quiver(x[::2,::2],y[::2,::2],ux,vy,color='white',angles='xy',scale_units='xy',scale=key/3,width=.0025)
    axes[0].quiverkey(q,.86,1.08,key,f'{key:g} m/s',labelpos='E',color='black')
    fig.suptitle(f'Actual moving-IBM fan startup | t = {time*1000:.2f} ms | z = {centres[2][k]:.3g} mm\nInstantaneous laminar field; gray = solid centre classification; not a settled cooling result',fontsize=12)
    fig.savefig(a.run/'fan_snapshot.png',dpi=160);plt.close(fig)
    audit=dict(**window,velocity_max_m_s=maxv,fluid_pressure_min_Pa=float(pressure[fluid].min()),fluid_pressure_max_Pa=float(pressure[fluid].max()),
        finite=bool(np.isfinite(pressure).all() and all(np.isfinite(v).all() for v in faces)),scope='Saved instantaneous field diagnostics; no steady, grid or wall accuracy claim')
    (a.run/'snapshot_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8');print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
