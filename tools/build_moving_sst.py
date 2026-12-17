"""Add guarded SST stress API to an immutable accepted full-moving native build."""
from pathlib import Path
import argparse,json,os,sys,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from build_native_solid import replace_once,routine_patch
from build_lica import FLAGS
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity([4,5]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base=a.from_build.resolve();out=a.output.resolve();meta=json.loads((base/'live_provenance.json').read_text())
    if not meta.get('joint_projection_API') or not meta.get('native_formatted_timestamp_disabled'):raise ValueError('Accepted joint moving native API with startup fix required')
    for n,h in meta['compiled_source_sha256'].items():
        if sha(base/(n+'.f90'))!=h:raise ValueError('Archived native source changed: '+n)
    shutil.copytree(base,out);s=(out/'fan_lowmach_state.f90').read_text()
    s=replace_once(s,'contains',' logical::fan_sst_active=.false.\n real(c_double),allocatable::fan_sst_nut(:,:,:)\ncontains')
    s=replace_once(s,'end module',(ROOT/'src/fan_sst_api.inc').read_text()+'\nend module');(out/'fan_lowmach_state.f90').write_text(s,encoding='utf-8')
    api=(out/'fan_live_density_api.f90').read_text()
    api=replace_once(api,'.2d0*MINVAL(LM_RHO)/(REI*(','.2d0*MINVAL(LM_RHO)/((REI+2d0*MAXVAL(TNU))*(')
    # The replacement adds one matched parenthesis around REI+2*TNU only.
    api=replace_once(api,'      CALL FAN_DENSITY_BEGIN()','      IF(FAN_SST_ACTIVE)CALL FAN_SST_REFRESH()\n      CALL FAN_DENSITY_BEGIN()')
    api=replace_once(api,'            CALL RHSNLHS', '            IF(FAN_SST_ACTIVE)CALL FAN_SST_REFRESH()\n            CALL RHSNLHS')
    def rhs(s):
        s=replace_once(s,'ONLY: LM_FACE,LM_REFERENCE_DENSITY,LM_DILATION','ONLY: LM_FACE,LM_REFERENCE_DENSITY,LM_DILATION,FAN_SST_ACTIVE')
        s=s.replace('IF (ILES.EQ.1) THEN','IF (ILES.EQ.1.OR.FAN_SST_ACTIVE) THEN')
        return s.replace('FLOAT(ILES)','MERGE(1D0,0D0,ILES.EQ.1.OR.FAN_SST_ACTIVE)')
    api=routine_patch(api,'RHS',rhs)
    api=replace_once(api,'USE LICA_LOWMACH_STATE,ONLY:FAN_DENSITY_SAVE_FREE','USE LICA_LOWMACH_STATE,ONLY:FAN_DENSITY_SAVE_FREE,FAN_SST_ACTIVE')
    api=replace_once(api,'      CALL RHS\n','      IF(FAN_SST_ACTIVE)CALL RHSSGS\n      CALL RHS\n')
    (out/'fan_live_density_api.f90').write_text(api,encoding='utf-8')
    cfg=json.loads((ROOT/'private/local_environment.json').read_text());compiler=cfg['compiler'];env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','');commands=[]
    with (out/'sst_build.log').open('w',encoding='utf-8') as log:
        for n in ['fan_lowmach_state','ambient_boundaries','fan_live_density_api']:
            command=[compiler,*FLAGS,'-fmax-stack-var-size=4096','-fcheck=bounds','-c',n+'.f90','-o',n+'.o'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        names=list(meta['compiled_source_sha256']);command=[compiler,'-fopenmp','-shared',*[n+'.o' for n in names],'-o','fan_live.dll'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    result=dict(meta,base_moving_build=str(base),commands=commands,dll_sha256=sha(out/'fan_live.dll'),compiled_source_sha256={n:sha(out/(n+'.f90')) for n in names},moving_SST_stress_API=True,moving_SST_verified=False,SST_momentum_time_order='first-order; lagged rho*nu_t during each physical interval; turbulent diffusion in explicit dt limit',SST_wall_stress_scope='Actual native moving-IBM velocities; zero viscosity inside/on actual solid stress nodes with original edge interpolation. First-order viscosity extension, not sharp wall traction.',pressure_definition='Mechanical modified pressure; isotropic turbulent normal stress absorbed in pressure')
    result['extension_source_sha256']=dict(meta['extension_source_sha256'],**{n:sha(ROOT/n) for n in ['tools/build_moving_sst.py','src/fan_sst_api.inc']});atomic_json(out/'live_provenance.json',result);print(out/'fan_live.dll')


if __name__=='__main__':main()
