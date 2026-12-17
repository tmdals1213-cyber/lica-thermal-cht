"""Report converged Gyroid fields with dimensional legends and bypass flux.

Optional --wait observes an existing run only, and never starts a solver.
"""
from pathlib import Path
import argparse, json, os, sys, time
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from lica_thermal.runner import atomic_json


def report(run,out,snapshot=False):
    spec=json.loads((run/'input.json').read_text())
    if snapshot:
        # One atomic checkpoint contains both fields and their matching history.
        with np.load(run/'checkpoint.npz') as data:f={k:data[k].copy() for k in data.files}
        history=json.loads(str(f['history_json']))
        result=dict(passed=False,coupled_steady_converged=False,outer_iterations=int(f['iteration']),
                    elapsed_s=None,metrics=history[-1])
    else:
        result=json.loads((run/'result.json').read_text())
        if not result['passed'] or not result['coupled_steady_converged']:
            raise ValueError('A converged coupled run is required for a final report')
        history=json.loads((run/'history.json').read_text())
        with np.load(run/'fields.npz') as data:f={k:data[k].copy() for k in data.files}
    core=next(b for b in spec['thermal_model']['bodies'] if b['name']=='gyroid')['geometry']
    edges=[f['edges_'+a] for a in 'xyz'];centres=[(e[1:]+e[:-1])/2 for e in edges]
    # Net axial mass at an internal x face: geometric split, not tracer provenance.
    target=(core['lower_m'][0]+core['upper_m'][0])/2
    ix=int(np.argmin(abs(edges[0]-target)))
    area=np.diff(edges[1])[:,None]*np.diff(edges[2])[None,:]
    mass=f['face_velocity_0'][ix]*f['face_density_0'][ix]*area
    in_core=((centres[1]>=core['lower_m'][1])&(centres[1]<core['upper_m'][1]))[:,None] & \
            ((centres[2]>=core['lower_m'][2])&(centres[2]<core['upper_m'][2]))[None,:]
    core_mass=float(mass[in_core].sum());total=float(mass.sum())
    if total<=0:raise ValueError('Positive net flow required')
    pressure=[]
    for x in (.004,.036):
        i=int(np.argmin(abs(centres[0]-x)));mask=f['fluid_mask'][i]
        weights=f['density_kg_m3'][i]*f['u_m_s'][i]*area
        if weights[mask].min()<-1e-14:raise ValueError('Reporting plane has backflow')
        speed2=sum(f[a+'_m_s'][i]**2 for a in 'uvw')
        pt=f['p_dynamic_Pa'][i]+.5*f['density_kg_m3'][i]*speed2
        pressure.append(dict(x_m=float(centres[0][i]),mass_weighted_total_pressure_Pa=float(np.sum(pt[mask]*weights[mask])/weights[mask].sum())))
    dp=pressure[0]['mass_weighted_total_pressure_Pa']-pressure[1]['mass_weighted_total_pressure_Pa']
    body={}
    for name,label in [('base',1),('gyroid',2)]:
        values=f['temperature_K'][f['body_ids']==label]
        body[name]=dict(minimum_K=float(values.min()),maximum_K=float(values.max()),mean_K=float(values.mean()))
    # Interface positions are shared Cartesian faces. Attribute each flux to
    # its actual solid neighbor rather than guessing body from face position.
    from lica_thermal.model import build
    m=build(spec['thermal_model']);qbody={name:0. for name in m.body_names[1:]}
    positions=f['interface_positions_m'];axes=f['interface_axis'];flux=f['interface_heat_solid_to_fluid_W_m2']
    widths=[np.diff(e) for e in edges]
    for axis in range(3):
        take=np.flatnonzero(axes==axis);pos=positions[take]
        indices=np.column_stack([np.clip(np.searchsorted(edges[a],pos[:,a],side='right')-1,0,len(centres[a])-1) for a in range(3)])
        # Face-normal coordinate lies exactly on an edge; round to its nearest
        # edge to avoid floating-point search ambiguity.
        edgeidx=np.rint((pos[:,axis]-edges[axis][0])/widths[axis][0]).astype(int)
        left=indices.copy();right=indices.copy();left[:,axis]=edgeidx-1;right[:,axis]=edgeidx
        lb=m.labels[tuple(left.T)];rb=m.labels[tuple(right.T)]
        if not np.all((lb==0)^(rb==0)):raise ValueError('Saved interface does not match solid/fluid mask')
        solid=np.maximum(lb,rb)
        a=[v for v in range(3) if v!=axis];A=widths[a[0]][indices[:,a[0]]]*widths[a[1]][indices[:,a[1]]]
        for label,name in enumerate(m.body_names[1:],1):qbody[name]+=float(np.sum(flux[take][solid==label]*A[solid==label]))
    heat=result['metrics']['heat_solid_to_fluid_W']
    if abs(sum(qbody.values())-heat)>1e-8:raise ValueError('Body heat attribution differs from conserved total')
    metrics=dict(passed=result['passed'],coupled_steady_converged=result['coupled_steady_converged'],
        state='intermediate_not_converged' if snapshot else 'complete',
        outer_iterations=result['outer_iterations'],elapsed_s=result['elapsed_s'],
        shape=list(f['body_ids'].shape),body_temperatures=body,body_heat_to_fluid_W=qbody,
        total_heat_to_fluid_W=heat,outlet_bulk_temperature_K=result['metrics']['outlet_bulk_temperature_K'],
        base_peak_thermal_resistance_K_W=(body['base']['maximum_K']-spec['thermodynamics']['inlet_temperature_K'])/heat,
        mass_split=dict(x_m=float(edges[0][ix]),core_net_kg_s=core_mass,bypass_net_kg_s=total-core_mass,
                       core_fraction=core_mass/total,bypass_fraction=1-core_mass/total,
                       reverse_mass_magnitude_kg_s=float(-mass[mass<0].sum()),
                       meaning='Net axial mass through the core envelope at one section; not full trajectories or residence times'),
        pressure_planes=pressure,total_pressure_difference_Pa=dp,
        fluid_power_between_planes_W=dp*result['metrics']['inlet_volume_m3_s'],
        pressure_scope='Includes duct losses between these planes, not isolated-core loss or fan electrical power',
        relative_mass_defect=result['metrics']['relative_boundary_mass_defect'],relative_energy_imbalance=result['metrics']['relative_energy_imbalance'],
        scope=('Intermediate saved nonlinear iterate; not a physical-time frame or accepted steady result. ' if snapshot else 'Converged coarse whole-cell stationary CHT commissioning. ')+
              'No sharp thermal IBM, mesh-independent performance, rotating fan or optimum established.')
    out.mkdir(parents=True,exist_ok=False);atomic_json(out/'metrics.json',metrics)
    plot(f,spec,history,metrics,out)
    return metrics


def plot(f,spec,history,r,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colors,cm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from plot_longitudinal_fin import polygons
    edges=[f['edges_'+v]*1000 for v in 'xyz'];centres=[(e[1:]+e[:-1])/2 for e in edges]
    plt.rcParams.update({'font.size':10})
    fig=plt.figure(figsize=(15,10));gs=fig.add_gridspec(2,2,left=.065,right=.94,top=.88,bottom=.18,wspace=.32,hspace=.38)
    ax=fig.add_subplot(gs[0,0],projection='3d');polys,temp=polygons(f);temp=temp-273.15
    norm=colors.Normalize(float(temp.min()),float(temp.max()))
    ax.add_collection3d(Poly3DCollection([np.asarray(p)[:,[0,2,1]] for p in polys],facecolors=cm.inferno(norm(temp)),edgecolors='none'))
    ax.set(xlim=(0,40),ylim=(0,12),zlim=(-2,10),xlabel='x [mm]',ylabel='z [mm]')
    ax.text2D(.01,.93,'Height y [mm]',transform=ax.transAxes,fontsize=9)
    ax.set_box_aspect((3,1,1));ax.view_init(27,-64);ax.set_title('Computed solid temperature | actual cells')
    fig.colorbar(cm.ScalarMappable(norm=norm,cmap='inferno'),ax=ax,pad=.12,shrink=.65,label='Solid temperature [deg C]')
    ax=fig.add_subplot(gs[0,1]);j=int(np.argmin(abs(centres[1]-4)))
    mask=f['fluid_mask'][:,j,:];speed=np.sqrt(sum(f[a+'_m_s'][:,j,:]**2 for a in 'uvw'))
    im=ax.pcolormesh(edges[0],edges[2],np.ma.masked_where(~mask,speed).T,shading='flat',cmap='viridis',vmin=0)
    ax.set_facecolor('#aeb7c2');ax.set(xlabel='x [mm]',ylabel='z [mm]',title=f'Pore and bypass flow | y = {centres[1][j]:.2f} mm')
    X,Z=np.meshgrid(centres[0],centres[2],indexing='ij');step=(slice(None,None,3),slice(None,None,2))
    u=np.ma.masked_where(~mask,f['u_m_s'][:,j,:]);w=np.ma.masked_where(~mask,f['w_m_s'][:,j,:])
    vkey=.1;ar=ax.quiver(X[step],Z[step],u[step],w[step],scale_units='xy',angles='xy',scale=.06,color='white',width=.004)
    ax.quiverkey(ar,.77,.94,vkey,'0.1 m/s',labelpos='E',color='black');fig.colorbar(im,ax=ax,label='Speed [m/s]',pad=.03)
    ax=fig.add_subplot(gs[1,0]);mid=int(np.argmin(abs(centres[2]-6)))
    mask=f['fluid_mask'][:,:,mid];im=ax.pcolormesh(edges[0],edges[1],np.ma.masked_where(~mask,f['temperature_K'][:,:,mid]-273.15).T,cmap='inferno',shading='flat',vmin=26.85)
    ax.set_facecolor('#aeb7c2');ax.set(xlabel='x [mm]',ylabel='y [mm]',title=f'Computed air temperature | z = {centres[2][mid]:.2f} mm')
    fig.colorbar(im,ax=ax,label='Air temperature [deg C]',pad=.03)
    ax=fig.add_subplot(gs[1,1]);values=[r['mass_split']['core_fraction']*100,r['mass_split']['bypass_fraction']*100]
    bars=ax.bar(['Inside core envelope','Side + top bypass'],values,color=['#d69642','#527f9c'],width=.6)
    ax.set(ylim=(0,max(100,max(values)*1.15)),ylabel='Net axial mass flow [%]',title=f"Flow split at x = {r['mass_split']['x_m']*1000:.1f} mm")
    for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,v+2,f'{v:.1f}%',ha='center',fontweight='bold')
    title='first converged calculation' if r['passed'] else f"intermediate iterate {r['outer_iterations']} | NOT converged"
    fig.suptitle('Gyroid CHT | '+title,fontsize=20,fontweight='bold',y=.97)
    base=r['body_temperatures']['base']['maximum_K']-273.15
    fig.text(.5,.12,f"Base peak: {base:.2f} deg C  |  Heat to air: {r['total_heat_to_fluid_W']:.3f} W  |  Plane-to-plane total pressure drop: {r['total_pressure_difference_Pa']:.4f} Pa",ha='center',fontweight='bold')
    fig.text(.5,.08,'Air: 300 K, 0.1 m/s; 0.2 W heating; ideal base/core contact. Gray on slices = solid. Every scalar color has a dimensional legend.',ha='center',fontsize=9)
    fig.text(.5,.04,'19,440 cells; steady original-LICA flow + SST + joint fluid/solid heat + density feedback.\nCoarse whole-cell surfaces: no grid-independent performance or sharp thermal IBM claim.',ha='center',fontsize=9,color='#46515c')
    fig.savefig(out/'results.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--wait',action='store_true');mode.add_argument('--snapshot',action='store_true');a=p.parse_args()
    proc=psutil.Process();proc.cpu_affinity([20,21])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    owner=dict(active=True,runner_pid=proc.pid,runner_create_time=proc.create_time(),
               run=str(a.run.resolve()),output=str(a.output.resolve()),role='one_shot_gyroid_report',cpu_affinity=proc.cpu_affinity())
    statuspath=a.run/'gyroid_report_status.json';ownerpath=a.run/'gyroid_report_owner.json'
    if a.wait:atomic_json(ownerpath,owner)
    try:
        if a.wait:
            atomic_json(statuspath,dict(state='waiting_for_existing_solver',active_solvers=0))
            expected=json.loads((ROOT/'runs/active_run.json').read_text())
            if not Path(expected['run']).is_relative_to(a.run.resolve()):raise RuntimeError('Active owner belongs to another run')
            deadline=time.monotonic()+14400
            while not (a.run/'result.json').exists():
                status=json.loads((a.run/'status.json').read_text())
                if status['state']=='failed':raise RuntimeError(status)
                try:q=psutil.Process(expected['runner_pid'])
                except psutil.NoSuchProcess:raise RuntimeError('Existing solver exited without final result')
                if abs(q.create_time()-expected['runner_create_time'])>.001:raise RuntimeError('Existing solver PID was reused')
                if time.monotonic()>deadline:raise TimeoutError('Report wait exceeded four hours; solver was not altered')
                time.sleep(15)
            atomic_json(statuspath,dict(state='postprocessing',active_solvers=0))
        metrics=report(a.run.resolve(),a.output.resolve(),snapshot=a.snapshot)
        if a.wait:atomic_json(statuspath,dict(state='complete',active_solvers=0,output=str(a.output.resolve()),passed=True))
        print(json.dumps(metrics,indent=2))
    except BaseException as exc:
        if a.wait:atomic_json(statuspath,dict(state='failed',active_solvers=0,error=str(exc)))
        raise
    finally:
        if a.wait:atomic_json(ownerpath,dict(owner,active=False))


if __name__=='__main__':main()
