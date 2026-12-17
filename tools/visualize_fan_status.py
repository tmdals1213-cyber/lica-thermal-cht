"""Read-only current overview and a short animation of saved native fan fields."""
from pathlib import Path
import argparse,os,sys,itertools,struct,shutil,json,hashlib
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from lica_thermal.fan_system import load,read_snapshot,analytic_fluid_mask,joined_history,cycle_statistics
from plot_fan_setup import box_faces


def angle_at(r,t):
    omega=r['rpm']*2*np.pi/60;rt=r['ramp_s']
    return omega*.5*(t-rt/np.pi*np.sin(np.pi*t/rt)) if t<rt else omega*(t-.5*rt)


def geometry(ax,s,t):
    r=s['rotor'];g=s['geometry'];polys=[]
    for b in g['heatsink_boxes_mm']:
        vertices=np.array(list(itertools.product(*zip(b['lower_mm'],b['upper_mm']))))
        polys+=box_faces(vertices[:,[0,2,1]])
    ax.add_collection3d(Poly3DCollection(polys,facecolors='#eab954',edgecolors='#966d20',linewidths=.3))
    beta=np.deg2rad(r['pitch_deg']);phase=angle_at(r,t);polys=[]
    half=[.5*(r['tip_radius_mm']-r['hub_radius_mm']),r['chord_mm']/2,r['thickness_mm']/2]
    for n in range(r['blades']):
        alpha=phase+2*np.pi*n/r['blades'];pts=[]
        for rr,c,b in itertools.product(*[[-v,v] for v in half]):
            rad=rr+.5*(r['tip_radius_mm']+r['hub_radius_mm']);tan=c*np.cos(beta)-b*np.sin(beta)
            x=-62.86+c*np.sin(beta)+b*np.cos(beta)
            y=rad*np.cos(alpha)-tan*np.sin(alpha);z=rad*np.sin(alpha)+tan*np.cos(alpha);pts.append([x,z,y])
        polys+=box_faces(np.asarray(pts))
    ax.add_collection3d(Poly3DCollection(polys,facecolors='#ce5963',edgecolors='#76353b',linewidths=.3))
    theta=np.linspace(0,2*np.pi,36);xx,aa=np.meshgrid([-62.86-r['hub_half_length_mm'],-62.86+r['hub_half_length_mm']],theta)
    ax.plot_surface(xx,r['hub_radius_mm']*np.sin(aa),r['hub_radius_mm']*np.cos(aa),color='#ce5963',linewidth=0)
    xlo=s['mesh']['lower_mm'][0];xhi=s['mesh']['upper_mm'][0]
    for x in [xlo,xhi]:ax.plot(np.full_like(theta,x),g['casing_radius_mm']*np.sin(theta),g['casing_radius_mm']*np.cos(theta),color='#8b9aab',lw=.7)
    for a in np.linspace(0,2*np.pi,8,endpoint=False):ax.plot([xlo,xhi],[g['casing_radius_mm']*np.sin(a)]*2,[g['casing_radius_mm']*np.cos(a)]*2,color='#8b9aab',alpha=.3,lw=.6)
    ax.quiver(-53,0,8,11,0,0,color='#167d9b',arrow_length_ratio=.2,lw=2)
    ax.text(-50,0,10,'+x',fontsize=9,color='#167d9b')
    ax.set(xlim=(xlo,xhi),ylim=(-12,12),zlim=(-12,12),xlabel='x [mm]',ylabel='z [mm]')
    ax.view_init(elev=24,azim=-66);ax.set_box_aspect((3.5,1,1));ax.tick_params(labelsize=8,pad=0)
    ax.text2D(.02,.88,'Height y [mm]',transform=ax.transAxes,fontsize=8)
    ax.legend(handles=[Patch(color='#ce5963',label='Rotating blades + hub'),Patch(color='#eab954',label='Fixed base + fins')],loc='upper center',bbox_to_anchor=(.5,1.12),ncol=2,fontsize=8,frameon=False)


def snapshot(run,field):
    s,edges,faces,p,nut,w=read_snapshot(run,field);t=w['snapshot_time_s'];mask=analytic_fluid_mask(s,edges,t)
    uvw=[.5*(v.take(range(v.shape[i]-1),axis=i)+v.take(range(1,v.shape[i]),axis=i)) for i,v in enumerate(faces)]
    centres=[.5*(e[1:]+e[:-1])*1000 for e in edges];k=int(np.argmin(abs(centres[2])))
    m=mask[:,:,k];u=uvw[0][:,:,k];v=uvw[1][:,:,k];length=np.hypot(u,v)
    direction=[np.where(m&(length>1e-8),a/np.maximum(length,1e-30),np.nan) for a in [u,v]]
    return dict(spec=s,edges=[e*1000 for e in edges],centres=centres,k=k,time=t,mask=m,u=u,p=p[:,:,k],direction=direction,field=str(field),run=str(run))


def field_clock(path,tref):
    with path.open('rb') as f:
        n=struct.unpack('<i',f.read(4))[0];f.seek(n+4,1)
        n=struct.unpack('<i',f.read(4))[0];record=f.read(n)
    return struct.unpack_from('<d',record,16)[0]*tref


def section(ax,d,kind,limit,arrows=False):
    values=d[kind];data=np.ma.array(values.T,mask=~d['mask'].T);ax.set_facecolor('#aab5bf')
    mesh=ax.pcolormesh(d['edges'][0],d['edges'][1],data,cmap='RdBu_r',vmin=-limit,vmax=limit,shading='flat',rasterized=True)
    ax.set(xlabel='x [mm]',ylabel='y [mm]');quiver=None
    if arrows:
        x,y=np.meshgrid(d['centres'][0],d['centres'][1],indexing='ij')
        quiver=ax.quiver(x[::2,::2],y[::2,::2],d['direction'][0][::2,::2],d['direction'][1][::2,::2],angles='xy',scale_units='xy',scale=.6,color='#1e2933',width=.0028)
    return mesh,quiver


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--movie',action='store_true');a=parser.parse_args()
    proc=psutil.Process();cpus=proc.cpu_affinity();proc.cpu_affinity(cpus[4:6] if len(cpus)>=6 else cpus[:1])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run=a.run.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    fields=sorted((run/'case').glob('fld[0-9]*'));field=fields[-2] if len(fields)>1 else fields[-1];d=snapshot(run,field)
    spec=d['spec'];history=joined_history(run);history=history[history['time_s']<=d['time']+1e-12];stats=cycle_statistics(run)
    start=load(run/'run_identity.json').get('average_reset')
    mean_start=history['time_s'][-1]-history['sample_time_s'][-1] if start else spec['solve']['sample_start_s']
    sample=max(0,d['time']-mean_start);required=3*60/abs(spec['rotor']['rpm'])
    ulimit=np.ceil(np.max(abs(d['u'][d['mask']]))*20)/20;plimit=np.ceil(np.max(abs(d['p'][d['mask']]))*50)/50
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(14,9));gs=fig.add_gridspec(2,2,left=.065,right=.94,bottom=.22,top=.87,hspace=.38,wspace=.3)
    ax=fig.add_subplot(gs[0,0],projection='3d');geometry(ax,spec,d['time'])
    ax.text2D(.5,.015,'Analytic demonstration geometry',transform=ax.transAxes,ha='center',fontsize=9,color='#526273')
    ax=fig.add_subplot(gs[0,1]);ax.plot(history['time_s'],history['Q_inlet_m3_s']*1e6,label='Inlet',lw=1)
    ax.plot(history['time_s'],history['Q_outlet_m3_s']*1e6,label='Outlet',lw=1)
    ax.axvspan(mean_start,d['time'],color='#5ca995',alpha=.22,label='Fresh averaging in progress')
    ax.set(xlabel='Physical time [s]',ylabel='Calculated flow [mL/s]',title='Fan-driven flow | no prescribed inlet speed');ax.legend(fontsize=8,loc='lower right');ax.grid(alpha=.2)
    ax=fig.add_subplot(gs[1,0]);mesh,_=section(ax,d,'u',ulimit,True);fig.colorbar(mesh,ax=ax,pad=.025,label='Axial velocity Ux [m/s]')
    ax.set_title('Velocity section | arrows show direction only',fontsize=11)
    ax=fig.add_subplot(gs[1,1]);mesh,_=section(ax,d,'p',plimit);fig.colorbar(mesh,ax=ax,pad=.025,label='Static pressure [Pa]');ax.set_title('Pressure section | relative to ambient',fontsize=11)
    fig.suptitle('Fan-driven heatsink | current calculated flow',fontsize=19,weight='bold',y=.975)
    fig.text(.5,.925,f"500 rpm target  |  56 × 32 × 32 cells  |  Snapshot t = {d['time']:.4f} s  |  Section z = {d['centres'][2][d['k']]:.3f} mm",ha='center',fontsize=11)
    progress=min(100,sample/required*100)
    fig.text(.5,.145,f"Flow-repeatability gate passed  →  Fresh averaging {progress:.0f}%  →  CHT temperature  →  Same-rpm no-fin comparison",ha='center',fontsize=11,weight='bold',color='#255664')
    fig.text(.5,.095,'Geometry colors identify bodies; contour colors are calculated SI values. Gray cells = solid. Arrows show the in-plane velocity direction, not particle paths.',ha='center',fontsize=9)
    fig.text(.5,.055,'Laminar, constant-density moving IBM. Accepted temperature/cooling results are not available yet; rotating-wall SST is not connected.\nCoarse implementation example; integrated flow repeatability does not establish full-field convergence or model/grid accuracy.',ha='center',fontsize=9,color='#526273')
    fig.savefig(out/'fan_current.png',dpi=150);plt.close(fig)
    manifest=dict(snapshot_time_s=d['time'],snapshot_field=d['field'],flow_run=str(run),averaging_start_s=float(mean_start),sample_duration_at_snapshot_s=float(sample),required_sample_duration_s=required,
        latest_complete_rotation_outlet_m3_s=stats['rotations'][-1]['outlet_m3_s'],statistics=stats,thermal_complete=False,moving_SST_connected=False,plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.movie:
        entries=[];source=run;tref=60/(abs(spec['rotor']['rpm'])*np.pi);period=60/abs(spec['rotor']['rpm'])
        while source:
            for f in sorted((source/'case').glob('fld[0-9]*'))[:-1]:
                t=field_clock(f,tref)
                if d['time']-period<=t<=d['time']+1e-12:entries.append((t,source,f))
            previous=load(source/'run_identity.json').get('resume');source=Path(previous) if previous else None
        entries.sort(key=lambda x:x[0]);entries=entries[-30:]
        frames=[snapshot(r,f) for t,r,f in entries];ulim=max(np.max(abs(x['u'][x['mask']])) for x in frames);plim=max(np.max(abs(x['p'][x['mask']])) for x in frames)
        ulim=np.ceil(ulim*20)/20;plim=np.ceil(plim*50)/50
        fig,axs=plt.subplots(2,1,figsize=(12,7.2));fig.subplots_adjust(left=.08,right=.90,bottom=.12,top=.87,hspace=.42)
        um,quiver=section(axs[0],frames[0],'u',ulim,True);pm,_=section(axs[1],frames[0],'p',plim)
        fig.colorbar(um,ax=axs[0],label='Axial velocity Ux [m/s]',pad=.02);fig.colorbar(pm,ax=axs[1],label='Static pressure [Pa]',pad=.02)
        axs[0].set_title('Computed velocity | arrows show direction only');axs[1].set_title('Computed static pressure | gray = solid')
        title=fig.suptitle('',fontsize=15,weight='bold',y=.96)
        fig.text(.5,.035,'Saved native solver frames, slowed playback; fixed color scales. No interpolated flow or illustrative particle trajectories.',ha='center',fontsize=9)
        def update(i):
            f=frames[i];um.set_array(np.ma.array(f['u'].T,mask=~f['mask'].T));pm.set_array(np.ma.array(f['p'].T,mask=~f['mask'].T))
            quiver.set_UVC(f['direction'][0][::2,::2],f['direction'][1][::2,::2]);title.set_text(f"Actual moving-IBM fan flow | t = {f['time']:.4f} s | 500 rpm")
            return um,pm,quiver,title
        ani=animation.FuncAnimation(fig,update,frames=len(frames),interval=200,blit=False)
        ffmpeg=shutil.which('ffmpeg')
        if not ffmpeg:raise RuntimeError('ffmpeg not available; overview is saved')
        plt.rcParams['animation.ffmpeg_path']=ffmpeg
        ani.save(out/'fan_flow.mp4',writer=animation.FFMpegWriter(fps=5,codec='libx264',extra_args=['-threads','1','-pix_fmt','yuv420p','-crf','20']),dpi=100)
        update(len(frames)//2);fig.savefig(out/'movie_preview.png',dpi=120);plt.close(fig)
        manifest['movie']=dict(frames=len(frames),first_time_s=frames[0]['time'],last_time_s=frames[-1]['time'],fps=5,uniform_playback_not_physical_speed=True,source_fields=[f['field'] for f in frames])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ['statistics','movie']},indent=2))


if __name__=='__main__':main()
