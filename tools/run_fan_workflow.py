"""Serial actual-fan restart check, settling, fresh averages and load comparison.

Each child owns active_run.json. The workflow owns active_fan_workflow.json even
between children. STOP_AFTER_STAGE requests a safe stop before the next child.
This laminar workflow does not implement or claim rotating-wall SST.
"""
from pathlib import Path
import argparse,os,sys,json,time,subprocess
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from run_fan_system import execute
from lica_thermal.fan_system import read_snapshot,read_average,cycle_statistics,load
from lica_thermal.runner import atomic_json
from lica_thermal.cht import sha


def last_field(run):return sorted((run/'case').glob('fld[0-9]*'))[-1]


def restart_audit(full,split):
    a=read_snapshot(full,last_field(full));b=read_snapshot(split,last_field(split))
    diffs=[float(np.max(abs(x-y))) for x,y in zip(a[2]+[a[3]],b[2]+[b[3]])]
    identical=(full/'case/fan_average_restart.bin').read_bytes()==(split/'case/fan_average_restart.bin').read_bytes()
    spec=a[0];speed=abs(spec['rotor']['rpm'])*np.pi*spec['rotor']['reference_diameter_m']/60
    scales=[speed]*3+[spec['fluid']['rho_kg_m3']*speed**2]
    af=read_average(full);bf=read_average(split)
    average_diffs=[float(np.max(abs(x-y))) for x,y in zip(af[2]+[af[3],af[4]],bf[2]+[bf[3],bf[4]])]
    average_scales=scales+[speed*spec['rotor']['reference_diameter_m']]
    scaled=max(d/s for d,s in zip(diffs,scales));average_scaled=max(d/s for d,s in zip(average_diffs,average_scales))
    weight_error=abs(af[-1]['sample_duration_s']-bf[-1]['sample_duration_s'])
    result=dict(passed=bool(scaled<1e-10 and average_scaled<1e-10 and weight_error<1e-12),velocity_pressure_max_abs_differences=diffs,
        averaging_checkpoint_binary_identical=identical,full=str(full),split=str(split),
        maximum_scaled_native_difference=scaled,maximum_scaled_average_difference=average_scaled,average_field_max_abs_differences=average_diffs,
        average_weight_error_s=weight_error,scaled_tolerance=1e-10,
        scope='Same-build 60 versus 40+20 native steps and positive-weight statistics; numerical restart equivalence, not bitwise identity. Original strict binary audit retained in fan_workflow_001; no-restart OpenMP repeat already differs by 6.55e-12 Pa.')
    if abs(a[-1]['snapshot_time_s']-b[-1]['snapshot_time_s'])>1e-14:result['passed']=False
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cpus',type=int,default=4)
    p.add_argument('--restart-first',type=Path);p.add_argument('--restart-second',type=Path);a=p.parse_args()
    if bool(a.restart_first)!=bool(a.restart_second):raise ValueError('Supply both completed restart parts or neither')
    pilot=a.pilot.resolve();out=a.output.resolve();proc=psutil.Process()
    for name in ['active_run.json','active_fan_workflow.json','active_entrance_verification.json','active_matched_bulk.json']:
        path=ROOT/'runs'/name
        if not path.exists():continue
        owner=load(path)
        if owner.get('active'):
            try:other=psutil.Process(owner['runner_pid'])
            except psutil.NoSuchProcess:continue
            if abs(other.create_time()-owner['runner_create_time'])<.001:raise RuntimeError('Another owned calculation/controller is active')
    if load(pilot/'status.json').get('active_solvers') or load(pilot/'result.json')['steps']!=60:raise ValueError('Workflow requires the completed 60-step corrected pilot')
    out.mkdir(parents=True,exist_ok=False);owner=dict(active=True,run=str(out),runner_pid=proc.pid,runner_create_time=proc.create_time(),role='fan_serial_workflow')
    ownership=ROOT/'runs/active_fan_workflow.json';atomic_json(ownership,owner)
    proc.cpu_affinity(proc.cpu_affinity()[:a.cpus])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    sources=['tools/run_fan_system.py','tools/run_fan_workflow.py','tools/run_fan_thermal.py','tools/build_fan_cht.py','tools/fan_boundary_source.py',
             'src/fan_pressure_predictor.f90','src/fan_rotor_motion.f90','src/fan_observer.f90','lica_thermal/fan_system.py','lica_thermal/cht.py','lica_thermal/model.py','lica_thermal/projection.py']
    frozen={n:sha(ROOT/n) for n in sources};atomic_json(out/'frozen_sources.json',frozen)
    def stage(name,**info):
        if (out/'STOP_AFTER_STAGE').exists():raise RuntimeError('Owned workflow stopped between stages as requested; completed runs retained')
        if any(sha(ROOT/n)!=digest for n,digest in frozen.items()):raise RuntimeError('Frozen workflow source changed; stop before launching another calculation')
        atomic_json(out/'status.json',dict(state='running',stage=name,**info));print(name,flush=True)
        s=load(ROOT/'status.json');s.update(state='fan_serial_workflow_running',active_fan_workflow=str(out),fan_workflow_stage=name)
        atomic_json(ROOT/'status.json',s)
    try:
        if a.restart_first:
            stage('auditing_existing_restart_fields')
            first=a.restart_first.resolve();second=a.restart_second.resolve()
            identity=load(pilot/'run_identity.json')['identity']
            if any(load(r/'run_identity.json')['identity']!=identity for r in [first,second]):raise ValueError('Existing restart parts do not match pilot/source/physical input')
            if Path(load(second/'run_identity.json')['resume']).resolve()!=first or load(first/'result.json')['steps']!=40 or load(second/'result.json')['steps']!=20:
                raise ValueError('Existing restart lineage is not 40+20 steps')
        else:
            stage('native_restart_first_40_steps')
            first=out/'restart_first';execute(pilot/'input.json',first,steps=40,reuse_build=pilot/'build',cpus=a.cpus)
            stage('native_restart_last_20_steps')
            second=out/'restart_second';execute(pilot/'input.json',second,steps=20,reuse_build=pilot/'build',resume=first,cpus=a.cpus)
        receipt=restart_audit(pilot,second);atomic_json(out/'restart_check.json',receipt)
        if not receipt['passed']:raise RuntimeError('Native/averaging restart mismatch; inspect before long execution')
        stage('restart_passed_preparing_resistance_cases')
        template=load(ROOT/'cases/fan_heatsink.json');comparisons={}
        for variant in ['fin_loaded','base_only']:
            spec=json.loads(json.dumps(template));spec['name']='Actual fan '+variant
            if variant=='base_only':spec['geometry']['heatsink_boxes_mm']=[b for b in spec['geometry']['heatsink_boxes_mm'] if b['name']=='base']
            casefile=out/(variant+'.json');atomic_json(casefile,spec);previous=None;end=spec['solve']['end_time_s']
            for n in range(8):
                run=out/f'{variant}_settle_{n:02d}';stage('settling_'+variant,run=str(run),requested_end_s=end)
                result=execute(casefile,run,end_time=end,reuse_build=pilot/'build',resume=previous,cpus=a.cpus)
                statistics=cycle_statistics(run);atomic_json(run/'cycle_statistics.json',statistics)
                if statistics['periodic_flow_gate_passed']:break
                previous=run;end=result['time_s']+.6
            else:raise RuntimeError('Flow gate not reached in eight segments; retain results and diagnose/extend, not a completed prediction')
            stage('fresh_three_rotation_average_'+variant)
            mean=out/(variant+'_mean');start=result['time_s'];duration=3*60/abs(spec['rotor']['rpm'])
            execute(casefile,mean,end_time=start+duration,reuse_build=pilot/'build',resume=run,cpus=a.cpus,reset_average=True)
            window=read_average(mean)[-1]
            if abs(window['sample_start_s']-start)>1e-9 or window['sample_duration_s']<duration-1e-9:raise RuntimeError('Fresh three-rotation averaging window incomplete')
            if not cycle_statistics(mean)['periodic_flow_gate_passed']:raise RuntimeError('Operating flow drifted during fresh averaging; inspect before using CHT')
            stage('mean_flow_cht_'+variant)
            thermal=out/(variant+'_thermal')
            with (out/(variant+'_thermal.log')).open('w') as log:
                subprocess.run([sys.executable,str(ROOT/'tools/run_fan_thermal.py'),'--flow-run',str(mean),'--output',str(thermal)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            result=load(thermal/'result.json')
            if not result['passed']:raise RuntimeError('Thermal balance or constant-property scope check failed; inspect, do not accept')
            comparisons[variant]=dict(flow_run=str(mean),thermal_run=str(thermal),flow_m3_s=result['outlet_m3_s'],peak_base_temperature_K=result['peak_base_temperature_K'],
                outlet_bulk_temperature_K=result['outlet_bulk_temperature_K'],native_static_pressure=result['native_static_pressure'],thermal=result['thermal'])
            atomic_json(out/'comparison.json',dict(state='partial',cases=comparisons))
        q0=comparisons['base_only']['flow_m3_s'];q1=comparisons['fin_loaded']['flow_m3_s']
        comparison=dict(state='laminar_comparison_complete',cases=comparisons,relative_flow_change_with_fins=(q1-q0)/q0,
            peak_base_temperature_change_with_fins_K=comparisons['fin_loaded']['peak_base_temperature_K']-comparisons['base_only']['peak_base_temperature_K'],
            moving_SST_connected=False,scope='Analytic actual-rotor demonstration, constant-density laminar moving IBM and downstream mean-flow CHT; grid/model accuracy and rotating-wall SST remain separate incomplete work')
        atomic_json(out/'comparison.json',comparison);atomic_json(out/'status.json',dict(state='laminar_comparison_complete_moving_SST_pending',active=False))
        s=load(ROOT/'status.json');s.update(state='fan_laminar_comparison_complete_moving_SST_pending',active_solvers=0,active_fan_workflow=None,fan_comparison=str(out/'comparison.json'));atomic_json(ROOT/'status.json',s)
    except BaseException as exc:
        atomic_json(out/'status.json',dict(state='failed_or_checkpointed_stop',error=str(exc),active=False))
        s=load(ROOT/'status.json');s.update(state='fan_workflow_needs_followup',active_solvers=0,active_fan_workflow=None,fan_workflow_error=str(exc));atomic_json(ROOT/'status.json',s)
        raise
    finally:atomic_json(ownership,dict(owner,active=False))


if __name__=='__main__':main()
