from common import *
import argparse
from geometry import BrakeCut
from projection import BrakeProjection
from thermal import CutCooling
from transient_thermal import TransientCooling
from lica_thermal.gyroid_native import NativeGyroid
ap=argparse.ArgumentParser();ap.add_argument('--rpm',type=int,required=True);ap.add_argument('--label',default='01');ap.add_argument('--threads',type=int,default=2);a=ap.parse_args()
os.environ['OMP_NUM_THREADS']=str(a.threads)
(CASE/'qa').mkdir(exist_ok=True)
g=BrakeCut(cfg_copy(.016)).build();folder=CASE/'qa'/('rpm_'+str(a.rpm)+'_'+a.label);folder.mkdir(exist_ok=False);buildfolder=CASE/'qa/native_build'
if not buildfolder.exists():build_native(buildfolder,g.shape)
with (folder/'grid.dat').open('w') as f:
 f.write(' '.join(str(n+1) for n in g.shape)+'\n');f.write(' '.join(str(e[-1]/.02) for e in g.edges)+'\n')
 for e in g.edges:f.write(' '.join(str(v/.02) for v in e)+'\n')
p=BrakeProjection(g,a.rpm);u,q,pressure,audit=p.project([np.zeros_like(ar) for ar in p.g.areas],.0001)
native=NativeGyroid(buildfolder,folder,CFG['air']['nu_m2_s'],threads=a.threads);thermal=TransientCooling(g,a.rpm,.0001,threads=a.threads);theta=thermal.initial.copy();records=[];thermal_time=0.
for step in range(1,5):
 dt=.0001 if step<3 else .00005;thermal_time+=dt
 for stage in (1,2,3):
  predicted,stage_dt=native.call('stage',dt,stage,u);u,q,pressure,audit=p.project(predicted,stage_dt)
 reference=CutCooling(g,q,a.rpm,dt,direct_backend='pardiso',threads=a.threads)
 expected,reference_row,reference_wall=reference.step(theta,thermal_time)
 actual,row,wall=thermal.advance(theta,thermal_time,dt,q)
 difference=float(np.max(abs(actual-expected)));assert difference<2e-7,difference
 donor,recv,rate,out,boundary,incoming=thermal.transport(q)
 uniform=thermal.fixed_operator@np.ones(thermal.n)+out-np.bincount(recv,weights=rate,minlength=thermal.n)-incoming
 assert np.max(abs(uniform))<1e-10,float(np.max(abs(uniform)))
 records.append(dict(step=step,dt=dt,temperature_difference_K=difference,wall_difference_K=float(np.max(abs(wall-reference_wall))),projection=audit,thermal=row,uniform_error=float(np.max(abs(uniform)))))
 theta=actual
 if hasattr(reference.factor,'close'):reference.factor.close()
native.call('close');report=dict(passed=True,rpm=a.rpm,parallel=native.parallel_audit,checks=records,physical_clock_s=thermal_time,scope='Actual native RK3 with separate physical and RK stage time increments; current-flux block-preconditioned energy versus independently assembled full implicit matrices')
write(folder/'report.json',report);print(json.dumps(dict(passed=True,rpm=a.rpm,parallel=native.parallel_audit,max_temperature_difference_K=max(x['temperature_difference_K'] for x in records),max_energy_defect_J=max(abs(x['thermal']['total_energy_defect_J']) for x in records))),flush=True)
