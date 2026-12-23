"""Native LICA 3D component flow and shared-cut CHT for a CPU cooling loop."""
from pathlib import Path
import os,sys,json,argparse,time,gc,shutil
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection
from lica_thermal.gyroid_native import NativeGyroid
from lica_thermal.gyroid_steady import solve as steady_solve
from lica_thermal.gyroid_cut_cht import solve as energy_solve
from lica_thermal.gyroid_exchanger import WATER,MU
from lica_thermal.gyroid_performance import pressure_metrics
from lica_thermal.resources import select_cpu_affinity
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha
from build_gyroid_native import build


def heater(g,power):
    lo=np.array([.01,0,.01]);hi=np.array([.03,.0005,.03]);p=g.cell_centres
    amount=np.prod(np.maximum(0,np.minimum(p+g.h/2,hi)-np.maximum(p-g.h/2,lo)),axis=-1)
    if abs(amount.sum()-np.prod(hi-lo))>1e-14:raise ValueError('Heater footprint integration differs')
    if np.any((amount>0)&(g.volume[0]<=0)):raise ValueError('Heater lies outside the solid')
    source=np.zeros_like(g.volume);source[0]=amount/amount.sum()*power;return source


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--component',choices=['cold_plate','exchanger'],required=True)
    ap.add_argument('--h-mm',type=float,default=.5);ap.add_argument('--flow-L-min',type=float,required=True)
    ap.add_argument('--pitch-mm',type=float,default=8.);ap.add_argument('--heater-W',type=float,default=200.)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--resume',action='store_true');ap.add_argument('--layered-package',action='store_true')
    ap.add_argument('--krylov-inner-m',type=int,default=80);ap.add_argument('--krylov-rdiff',type=float,default=1e-3)
    ap.add_argument('--flow-seed-run',type=Path);ap.add_argument('--inlet-profile',choices=['free','slot_parabolic','circular_parabolic'],default='free')
    ap.add_argument('--cold-plate-layout',choices=['tapered_ports','rectangular_headers'],default='tapered_ports')
    ap.add_argument('--projection-metric',choices=['full','fluid','fluid_cut_test'],default='full')
    ap.add_argument('--physical-refinement',action='store_true');ap.add_argument('--steady-method',choices=['legacy','globalized'],default='legacy')
    ap.add_argument('--local-mass-basis',action='store_true')
    ap.add_argument('--sheet-family',choices=['gyroid','primitive','diamond'],default='gyroid')
    ap.add_argument('--sheet-level',type=float);ap.add_argument('--check-ports',action='store_true')
    ap.add_argument('--axial-cycles',type=int)
    for key in ('grade','bend','taper'):ap.add_argument('--'+key,type=float,default=0.)
    ap.add_argument('--hot-start',type=str,help='Initial guess from a matching, failed high-flow run')
    ap.add_argument('--advection',choices=['centered','donor_cell'],default='centered');a=ap.parse_args()
    if (a.axial_cycles is not None or a.grade or a.bend or a.taper) and (a.hot_start or a.flow_seed_run):
        raise ValueError('Changed sheet geometry needs a new flow solution')
    proc=psutil.Process();threads=int(os.environ.get('GYROID_THREADS','2' if os.name=='nt' else '16'))
    affinity=select_cpu_affinity(proc.cpu_affinity(),threads,explicit=os.environ.get('GYROID_CPU_IDS'),windows=os.name=='nt');proc.cpu_affinity(affinity)
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5);os.environ['OMP_NUM_THREADS']=str(threads)
    if min(a.h_mm,a.flow_L_min,a.pitch_mm,a.heater_W)<=0:raise ValueError('Positive inputs required')
    mass=a.flow_L_min/60000*WATER['rho_kg_m3'];out=a.output.resolve();start=time.monotonic();native=None
    config=vars(a).copy();config['output']=str(out);config['flow_seed_run']=str(a.flow_seed_run) if a.flow_seed_run else None
    config.pop('resume');config['mass_flow_kg_s']=mass
    sources=['lica_thermal/'+v+'.py' for v in ('component_geometry','gyroid_cut','gyroid_ibm','gyroid_native','gyroid_steady','gyroid_cut_cht','gyroid_exchanger','thermal_linear','pressure_linear','cpu_stack')]
    sources+=['tools/run_cpu_loop_component.py','tools/build_gyroid_native.py','src/gyroid_native_api.f90','lica_thermal/native_advection.py','lica_thermal/cartesian_plate.py','lica_thermal/steady_globalized.py']
    if a.local_mass_basis:sources.append('lica_thermal/pressure_basis.py')
    if a.check_ports:sources.append('lica_thermal/sheet_audit.py')
    if (ROOT/'lica_thermal/mixed_outlet.py').is_file():sources.append('lica_thermal/mixed_outlet.py')
    frozen={n:sha(ROOT/n) for n in sources}
    if a.hot_start and (a.component!='exchanger' or a.steady_method!='globalized' or a.flow_seed_run):
        raise ValueError('Hot start only for the adaptive HX solver')
    if a.layered_package and a.component!='cold_plate':raise ValueError('Package is only supported on cold plate')
    seed=None
    if a.flow_seed_run and not a.resume:
        if a.advection!='centered' or a.inlet_profile!='free':raise ValueError('Changed discrete flow operator requires a fresh solve')
        original=a.flow_seed_run.resolve();old=json.loads((original/'case_config.json').read_text())
        for key in ('component','h_mm','pitch_mm','mass_flow_kg_s'):
            if old[key]!=config[key]:raise ValueError('Flow seed physical inputs differ: '+key)
        old_hashes=json.loads((original/'frozen_sources.json').read_text())
        for name in ['lica_thermal/'+n+'.py' for n in ('component_geometry','gyroid_cut','gyroid_ibm','gyroid_native','gyroid_exchanger')]+['src/gyroid_native_api.f90']:
            if old_hashes[name]!=frozen[name]:raise ValueError('Flow physics changed relative to seed: '+name)
        seed=original/'water_newton.npz'
        if not seed.exists():raise ValueError('Flow seed checkpoint missing')
    if a.resume:
        if json.loads((out/'case_config.json').read_text())!=config:raise ValueError('Restart inputs changed')
        if json.loads((out/'frozen_sources.json').read_text())!=frozen:raise ValueError('Restart sources changed')
        if (out/'result.json').exists() and json.loads((out/'result.json').read_text()).get('passed'):raise ValueError('Already complete')
    else:
        out.mkdir(parents=True,exist_ok=False);atomic_json(out/'case_config.json',config);atomic_json(out/'frozen_sources.json',frozen)
        for name in sources:
            dst=out/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
        if seed:
            shutil.copy2(seed,out/'water_seed.npz')
            atomic_json(out/'seed_provenance.json',dict(source=str(seed),sha256=sha(seed),
                scope='Initial guess from failed run, same flow physics/topology; convergence criteria unchanged, new Krylov controls recorded in case config'))
            seed=out/'water_seed.npz'
    def status(state,**kw):atomic_json(out/'status.json',dict(state=state,active_solvers=1,elapsed_s=time.monotonic()-start,**kw))
    try:
        status('building_component_geometry')
        g=ComponentCut(a.component,a.h_mm,a.pitch_mm,a.cold_plate_layout,a.sheet_family,a.sheet_level,
                       a.axial_cycles,a.grade,a.bend,a.taper).build()
        if a.check_ports:
            from lica_thermal.sheet_audit import check
            check(g)
        g.save(out/'geometry.npz');atomic_json(out/'geometry_audit.json',g.audit)
        folder=out/'native_build'
        if not a.resume:build(folder,g.shape,os.environ.get('GYROID_LICA_SOURCE'),os.environ.get('GYROID_COMPILER'),advection=a.advection)
        case=out/'case';case.mkdir(exist_ok=a.resume)
        with (case/'grid.dat').open('w') as f:
            f.write(' '.join(str(n+1) for n in g.shape)+'\n');f.write(' '.join(str(e[-1]/.02) for e in g.edges)+'\n')
            for e in g.edges:f.write(' '.join('%.17g'%(v/.02) for v in e)+'\n')
        native=NativeGyroid(folder,case,MU/WATER['rho_kg_m3']);flows=[];reports=[];hydraulics={}
        streams=[(1,'water')] if a.component=='cold_plate' else [(1,'hot'),(2,'cold')]
        for phase,name in streams:
            complete=out/(name+'_complete.json');path=out/(name+'_checkpoint.npz')
            if a.resume and complete.exists():
                receipt=json.loads(complete.read_text())
                if sha(path)!=receipt['checkpoint_sha256']:raise ValueError('Completed checkpoint differs')
                with np.load(path) as d:flows.append([d['volume_flux_'+str(k)].copy() for k in range(3)])
                reports.append(receipt['report']);hydraulics[name]=receipt['pressure'];continue
            status('assembling_'+name+'_surface_projection')
            profile=None
            if a.inlet_profile=='slot_parabolic':
                if a.component!='cold_plate':raise ValueError('Slot profile only valid for cold plate')
                half_width=.019 if a.cold_plate_layout=='rectangular_headers' else .004
                profile=lambda p:np.maximum(0,1-((p[:,1]-.005)/.002)**2)*np.maximum(0,1-((p[:,2]-.020)/half_width)**2)
            elif a.inlet_profile=='circular_parabolic':
                if a.component!='exchanger':raise ValueError('Circular profile is only for HX ports')
                centre_y=.020 if phase==1 else .008
                profile=lambda p:np.maximum(0,1-((p[:,1]-centre_y)**2+(p[:,2]-.014)**2)/.004**2)
            stream=StreamGeometry(g,phase);project=SurfaceProjection(stream,WATER['rho_kg_m3'],mass,'direct',inlet_profile=profile,projection_metric=a.projection_metric,physical_refinement=a.physical_refinement,local_mass_basis=a.local_mass_basis)
            atomic_json(out/(name+'_operator.json'),project.audit)
            if project.audit.get('factor_nnz',0)==0:raise RuntimeError('Direct pressure factorization failed; no fallback production solve')
            native.call('reset')
            velocity,flux,pressure,audit=project.project([np.zeros_like(v) for v in stream.areas],.0005)
            hot_guess=None
            if a.hot_start and name=='hot' and not a.resume:
                old=Path(a.hot_start);prior=json.loads((old/'case_config.json').read_text())
                oldhash=json.loads((old/'frozen_sources.json').read_text())
                for k in ('component','mass_flow_kg_s','h_mm','pitch_mm','projection_metric','physical_refinement','local_mass_basis','steady_method','inlet_profile','advection'):
                    if prior[k]!=config[k]:raise ValueError('Changed high-flow configuration '+k)
                if prior.get('sheet_family','gyroid')!=a.sheet_family or prior.get('sheet_level')!=a.sheet_level:raise ValueError('Changed sheet parameters')
                for k in ('lica_thermal/gyroid_ibm.py','lica_thermal/native_advection.py','lica_thermal/gyroid_native.py','src/gyroid_native_api.f90','lica_thermal/pressure_basis.py'):
                    if frozen[k]!=oldhash[k]:raise ValueError('Changed momentum operator '+k)
                if json.loads((old/'geometry_audit.json').read_text())['phase_volume_m3']!=g.audit['phase_volume_m3']:raise ValueError('Geometry volumes changed')
                path0=old/'hot_newton.npz';hot_guess=out/'hot_guess.npz'
                shutil.copy2(path0,hot_guess)
                if sha(path0)!=sha(hot_guess):raise ValueError('Unstable input checkpoint')
                atomic_json(out/'guess.json',dict(path=str(path0),sha256=sha(hot_guess)))
            def notify(record):
                if any(sha(ROOT/n)!=v for n,v in frozen.items()):raise RuntimeError('Running numerical source changed')
                status('solving_'+name+'_steady',**record);print(json.dumps(dict(stream=name,**record)),flush=True)
            if a.smoke:
                for stage in (1,2,3):
                    provisional,dt=native.call('stage',.0005,stage,velocity);velocity,flux,pressure,audit=project.project(provisional,dt)
                history=[];converged=False
            else:
                selected_solve=steady_solve
                if a.steady_method=='globalized':
                    from lica_thermal.steady_globalized import solve as selected_solve
                velocity,flux,pressure,history,audit=selected_solve(native,project,velocity,.0005,notify,100,
                    checkpoint_path=out/(name+'_newton.npz'),resume=a.resume,stop_requested=lambda:(out/'STOP_AFTER_STEP').exists(),
                    krylov_inner_m=a.krylov_inner_m,krylov_rdiff=a.krylov_rdiff,seed_checkpoint=seed if name=='water' else hot_guess)
                converged=True
            data=dict(pressure_Pa=pressure,pressure_defined=project.pressure_defined,
                      **{'velocity_'+str(k):v for k,v in enumerate(velocity)},**{'volume_flux_'+str(k):v for k,v in enumerate(flux)})
            np.savez_compressed(path,**data);atomic_json(out/(name+'_history.json'),history)
            dp=pressure_metrics(g,phase,data,station_offset_m=.001)
            dp['scope']='Signed flux-weighted total pressure between body-internal stations 1 mm from each port; remaining 1 mm end lengths and external fittings excluded'
            report=dict(name=name,steady_converged=converged,**audit)
            flows.append(flux);reports.append(report);hydraulics[name]=dp
            if converged:atomic_json(complete,dict(checkpoint_sha256=sha(path),report=report,pressure=dp))
            del project,stream,velocity,pressure,data;gc.collect()
        status('solving_conjugate_temperature')
        def thermal_notify(record):status('solving_conjugate_temperature',**record);print(json.dumps(dict(stream='thermal',**record)),flush=True)
        if a.component=='cold_plate' and a.layered_package:
            from lica_thermal.cpu_stack import solve as stack_solve
            temperature,stack,result=stack_solve(g,flows[0],a.heater_W,callback=thermal_notify)
            np.savez_compressed(out/'stack_temperature.npz',**stack)
        elif a.component=='cold_plate':
            source=heater(g,a.heater_W);zero=[np.zeros_like(f) for f in flows[0]]
            temperature,result=energy_solve(g,flows[0],zero,hot_K=303.15,cold_K=303.15,solver='ilu_lgmres',callback=thermal_notify,
                                            single_fluid=True,heat_source_W=source,solid_k_W_mK=390.)
            np.savez_compressed(out/'heater.npz',heat_source_W=source)
        else:
            temperature,result=energy_solve(g,*flows,hot_K=363.15,cold_K=303.15,solver='ilu_lgmres',callback=thermal_notify)
        np.savez_compressed(out/'temperature.npz',temperature_K=temperature,temperature_defined=np.isfinite(temperature))
        result.update(passed=not a.smoke and all(r['steady_converged'] for r in reports),
                      state='smoke_only_not_steady' if a.smoke else 'complete',component=a.component,
                      flows=reports,pressure=hydraulics,geometry=g.audit,input=config,active_solvers=0,
                      cpu_affinity=affinity,elapsed_s=time.monotonic()-start,
                      scope='Actual native LICA steady 3D momentum + conservative shared-cut water/solid energy; laminar constant properties; no assumed convection coefficient',
                      system_status='Independent CFD component; system coupling pending component operating maps',
                      accuracy_scope='First-order interface/ghost treatment; grid convergence pending')
        atomic_json(out/'result.json',result);atomic_json(out/'status.json',result)
        print(json.dumps({'state':result['state'],'passed':result['passed'],'heat_transfer_W':result['heat_transfer_W']}),flush=True)
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed',active_solvers=0,error=str(exc)[:1200],elapsed_s=time.monotonic()-start));raise
    finally:
        if native:native.call('close')


if __name__=='__main__':main()
