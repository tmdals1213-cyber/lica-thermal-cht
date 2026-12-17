"""Add nonlinear tensor divergence to an immutable moving SST-capable build."""
from pathlib import Path
import argparse,json,os,sys,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from build_native_solid import replace_once
from build_lica import FLAGS
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base=a.from_build.resolve();out=a.output.resolve();meta=json.loads((base/'live_provenance.json').read_text())
    if not meta.get('moving_SST_stress_API') or not meta.get('joint_projection_API'):raise ValueError('Accepted moving SST-capable native API required')
    for n,h in meta['compiled_source_sha256'].items():
        if sha(base/(n+'.f90'))!=h:raise ValueError('Archived native source changed: '+n)
    shutil.copytree(base,out);s=(out/'fan_lowmach_state.f90').read_text()
    s=replace_once(s,'contains',' logical::fan_tensor_active=.false.\n integer::fan_tensor_applications=0\n real(c_double),allocatable::fan_tensor_dynamic(:,:,:,:),fan_tensor_ax(:,:,:),fan_tensor_ay(:,:,:),fan_tensor_az(:,:,:)\ncontains')
    s=replace_once(s,'end module',(ROOT/'src/fan_tensor_api.inc').read_text()+'\nend module');(out/'fan_lowmach_state.f90').write_text(s,encoding='utf-8')
    api=(out/'fan_live_density_api.f90').read_text()
    api=replace_once(api,'ONLY:FAN_DENSITY_SAVE_FREE,FAN_SST_ACTIVE','ONLY:FAN_DENSITY_SAVE_FREE,FAN_SST_ACTIVE,FAN_TENSOR_RHS')
    api=replace_once(api,'      CALL FAN_DENSITY_SAVE_FREE()','      CALL FAN_TENSOR_RHS()\n      CALL FAN_DENSITY_SAVE_FREE()')
    (out/'fan_live_density_api.f90').write_text(api,encoding='utf-8')
    compiler=json.loads((ROOT/'private/local_environment.json').read_text())['compiler'];env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','');commands=[]
    with (out/'earsm_build.log').open('w',encoding='utf-8') as log:
        for n in ['fan_lowmach_state','ambient_boundaries','fan_live_density_api']:
            command=[compiler,*FLAGS,'-fmax-stack-var-size=4096','-fcheck=bounds','-c',n+'.f90','-o',n+'.o'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        names=list(meta['compiled_source_sha256']);command=[compiler,'-fopenmp','-shared',*[n+'.o' for n in names],'-o','fan_live.dll'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    result=dict(meta,base_moving_build=str(base),commands=commands,dll_sha256=sha(out/'fan_live.dll'),compiled_source_sha256={n:sha(out/(n+'.f90')) for n in names},moving_nonlinear_stress_API=True,moving_EARSM_verified=False,nonlinear_stress_time_order='First-order lagged rho*tau_ex, applied once before unforced predictor save; no reapplication during EOS/IBM Picard',nonlinear_stress_wall_scope='Shared staggered edge fluxes, zero stress at solid stress nodes; first-order Cartesian extension, not sharp traction')
    result['extension_source_sha256']=dict(meta['extension_source_sha256'],**{n:sha(ROOT/n) for n in ['tools/build_moving_earsm.py','src/fan_tensor_api.inc']});atomic_json(out/'live_provenance.json',result);print(out/'fan_live.dll')


if __name__=='__main__':main()
