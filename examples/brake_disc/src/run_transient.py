from common import *
import argparse,threading,traceback,psutil,csv
from geometry import BrakeCut
from projection import BrakeProjection
from transient_thermal import TransientCooling
from lica_thermal.gyroid_native import NativeGyroid
ap=argparse.ArgumentParser();ap.add_argument('--rpm',type=int,required=True);ap.add_argument('--threads',type=int,default=16);ap.add_argument('--run-name');ap.add_argument('--stop-after',type=int);ap.add_argument('--resume',action='store_true');ap.add_argument('--spacing',type=float);a=ap.parse_args()
if a.threads<1:ap.error('--threads must be positive')
os.environ['OMP_NUM_THREADS']=str(a.threads)
cfg=cfg_copy(a.spacing);rpm=a.rpm;folder=CASE/'runs'/(a.run_name or 'rpm_'+str(rpm));folder.mkdir(parents=True,exist_ok=a.resume);previous_status=json.loads((folder/'status.json').read_text()) if a.resume and (folder/'status.json').exists() else {};started=time.perf_counter();proc=psutil.Process();proc.cpu_percent()
source_names=['common.py','geometry.py','projection.py','surface_projection_base.py','thermal.py','transient_thermal.py','run_transient.py']
identity=dict(config=cfg,rpm=rpm,sources={name:sha(CASE/'src'/name) for name in source_names},core_sources={name:sha(LICA/name) for name in ('src/gyroid_native_api.f90','lica_thermal/gyroid_native.py','lica_thermal/gyroid_ibm.py','lica_thermal/pressure_direct.py','lica_thermal/native_advection.py','tools/build_gyroid_native.py','tools/run_native_channel.py','lica_thermal/atomic_io.py')})
state=dict(rpm=rpm,pid=os.getpid(),started_epoch=time.time(),status='running',stage='geometry',physical_time_s=0.,target_s=cfg['cooling']['end_s'],history=previous_status.get('history',[]),requested_threads=a.threads,scope='Time-resolved native RK3 air + implicit conservative air/metal energy; actual air viscosity throughout')
lock=threading.Lock();done=threading.Event();timers=dict(native_s=0.,pressure_s=0.,thermal_s=0.,io_s=0.);durations=[];last_record_time=-1.;last_frame_time=-1.
def status(**kw):
 with lock:state.update(kw);state['updated_epoch']=time.time();write(folder/'status.json',state)
def heartbeat():
 while not done.wait(5):
  try:status(cpu_percent=proc.cpu_percent(),rss_GiB=proc.memory_info().rss/1024**3,elapsed_s=time.perf_counter()-started)
  except Exception:pass
threading.Thread(target=heartbeat,daemon=True).start()
def snapshot():
 record=dict(identity=json.dumps(identity,sort_keys=True),time_s=t,step=step,theta=theta,cumulative_out_J=thermal.cumulative_out,cumulative_interface_J=thermal.cumulative_interface,**{'velocity_'+str(d):v for d,v in enumerate(u)})
 tmp=folder/'checkpoint.tmp'
 with tmp.open('wb') as f:np.savez_compressed(f,**record)
 tmp.replace(folder/'checkpoint.npz')
def viz(wall,row):
 stride=2;vel=np.stack([.5*(np.take(v,np.arange(g.shape[d]),axis=d)+np.take(v,np.arange(1,g.shape[d]+1),axis=d)) for d,v in enumerate(u)],axis=-1);sl=(slice(None,None,stride),)*3;v=vel[sl].copy();v[g.volume[1][sl]<.99*g.h**3]=0
 write(folder/'view.json',dict(rpm=rpm,qualification='Actual time-resolved native CFD + CHT snapshot',physical_time_s=t,spacing_m=g.h*stride,origin_m=[float(e[0]) for e in g.centres],shape=list(v.shape[:3]),velocity_ms=np.round(v,7).reshape(-1,3).tolist(),surface_points_m=g.patches['point'][::4].tolist(),surface_C=np.round(wall[::4]-273.15,5).tolist()))
 np.savez_compressed(folder/('frame_'+str(step).zfill(7)+'.npz'),time_s=t,temperature_K=thermal.full(theta),wall_K=wall,**{'velocity_'+str(d):v for d,v in enumerate(u)})
def placement(before):
 mapping={}
 for c in range(psutil.cpu_count()):
  try:mapping[c]=int(Path('/sys/devices/system/cpu/cpu'+str(c)+'/topology/core_id').read_text())
  except OSError:pass
 cores=set();active=0
 for th in proc.threads():
  if th.user_time+th.system_time-before.get(th.id,0)>0.001:
   active+=1
   try:cpus=os.sched_getaffinity(th.id)
   except OSError:continue
   if len(cpus)<=2:cores.update(mapping[c] for c in cpus if c in mapping)
 return dict(active_thread_count=active,observed_active_physical_cores=len(cores),physical_core_ids=sorted(cores),scope='CPU time advanced on threads bound to individual physical-core places')
try:
 status();g=BrakeCut(cfg).build()
 if not (folder/'geometry.npz').exists():g.save(folder/'geometry.npz');write(folder/'geometry_audit.json',g.audit)
 state['geometry']=g.audit
 buildfolder=CASE/'control'/('native_'+str(g.shape[0])+'_'+str(g.shape[1])+'_'+str(g.shape[2]))
 if not buildfolder.exists():status(stage='native_build');build_native(buildfolder,g.shape)
 with (folder/'grid.dat').open('w') as f:
  f.write(' '.join(str(n+1) for n in g.shape)+'\n');f.write(' '.join(str(e[-1]/.02) for e in g.edges)+'\n')
  for e in g.edges:f.write(' '.join(str(v/.02) for v in e)+'\n')
 status(stage='pressure_operator',message='Parallel direct pressure setup; no steady-flow Newton prerequisite')
 p=BrakeProjection(g,rpm);write(folder/'projection_audit.json',p.audit)
 u,q,pressure,audit=p.project([np.zeros_like(ar) for ar in p.g.areas],cfg['cooling']['dt_max_s'])
 native=NativeGyroid(buildfolder,folder,cfg['air']['nu_m2_s'],threads=a.threads);state['parallel']=native.parallel_audit
 state['pressure_parallel']=getattr(p.factor,'audit',{})
 status(stage='thermal_operator',message='Parallel factorization for checked thermal preconditioning')
 thermal=TransientCooling(g,rpm,cfg['cooling']['dt_max_s'],threads=a.threads);theta=thermal.initial.copy();t=0.;step=0
 if a.resume:
  with np.load(folder/'checkpoint.npz',allow_pickle=False) as z:
   if json.loads(str(z['identity']))!=identity:raise ValueError('Checkpoint physics/source identity differs')
   t=float(z['time_s']);step=int(z['step']);theta=z['theta'].copy();u=[z['velocity_'+str(d)].copy() for d in range(3)];thermal.cumulative_out=float(z['cumulative_out_J']);thermal.cumulative_interface=float(z['cumulative_interface_J'])
  state['history']=previous_status.get('history',[])
 native.call('reset');cpu_start=time.process_time();compute_start=time.perf_counter();threads_before={th.id:th.user_time+th.system_time for th in proc.threads()};initial_step=step
 status(stage='cooling',physical_time_s=t,step=step,message='Actual transient CFD + CHT advancing')
 with (folder/'accepted_steps.csv').open('a',newline='') as log:
  writer=None
  while t<cfg['cooling']['end_s']-1e-14:
   tic=time.perf_counter();speed=sum(float(np.max(abs(v))) for v in u);dt=min(cfg['cooling']['dt_max_s'],cfg['cooling']['courant']*g.h/max(speed,1e-30),cfg['cooling']['end_s']-t)
   for stage in (1,2,3):
    stamp=time.perf_counter();predicted,stage_dt=native.call('stage',dt,stage,u);timers['native_s']+=time.perf_counter()-stamp
    stamp=time.perf_counter();u,q,pressure,audit=p.project(predicted,stage_dt);timers['pressure_s']+=time.perf_counter()-stamp
   stamp=time.perf_counter();new,row,wall=thermal.advance(theta,t+dt,dt,q);timers['thermal_s']+=time.perf_counter()-stamp;theta=new;t+=dt;step+=1
   full=p.pack(u);row.update(step=step,dt_s=dt,courant_bound=dt*speed/g.h,max_fluid_velocity_ms=float(np.max(abs(full[p.free]))),max_ghost_velocity_ms=float(np.max(abs(full[p.ghost_rows]),initial=0)),relative_local_mass_defect=audit['relative_local_mass_defect'],wall_interpolation_residual_ms=audit['max_wall_interpolation_residual_m_s'],cumulative_energy_defect_J=float(thermal.capacity@theta)-thermal.initial_energy+thermal.cumulative_out)
   if abs(row['cumulative_energy_defect_J'])>1e-7*max(thermal.initial_energy,1.):raise RuntimeError('Cumulative energy balance failed')
   if writer is None:
    writer=csv.DictWriter(log,fieldnames=list(row))
    if log.tell()==0:writer.writeheader()
   writer.writerow(row)
   durations.append((dt,time.perf_counter()-tic));durations=durations[-100:]
   if t-last_record_time>=cfg['cooling']['history_every_s'] or step==1:state['history'].append(row);last_record_time=t
   if step%20==0 or step==1:
    total_dt=sum(v[0] for v in durations);wall_dt=sum(v[1] for v in durations);eta=(cfg['cooling']['end_s']-t)*wall_dt/total_dt
    status(latest=row,physical_time_s=t,step=step,dt_s=dt,eta_remaining_s=eta,seconds_per_step=wall_dt/len(durations),physical_seconds_per_wall_second=total_dt/wall_dt,profile=timers)
    print(json.dumps(dict(step=step,time_s=t,dt_s=dt,seconds_per_step=wall_dt/len(durations),eta_remaining_s=eta,max_fluid_velocity_ms=row['max_fluid_velocity_ms'])),flush=True)
   planned_stop=a.stop_after is not None and step-initial_step>=a.stop_after
   if t-last_frame_time>=cfg['cooling']['save_every_s'] or step==1 or planned_stop:
    stamp=time.perf_counter();snapshot();viz(wall,row);timers['io_s']+=time.perf_counter()-stamp;last_frame_time=t
   if planned_stop:status(status='paused',message='Planned bounded checkpoint stop; ready for exact-source resume',physical_time_s=t,latest=row);break
  else:status(status='complete',message='Time-resolved cooling interval complete',physical_time_s=t,latest=row,eta_remaining_s=0.)
  log.flush()
 snapshot();write(folder/'parallel_placement.json',placement(threads_before));write(folder/'performance.json',dict(compute_wall_s=time.perf_counter()-compute_start,cpu_s=time.process_time()-cpu_start,accepted_steps=step-initial_step,physical_time_s=t,profile=timers,parallel=native.parallel_audit,placement=placement(threads_before),mean_step_s=sum(v[1] for v in durations)/max(1,len(durations))))
 native.call('close')
except BaseException as e:status(status='failed',message=str(e),traceback=traceback.format_exc());traceback.print_exc();raise
finally:done.set()
