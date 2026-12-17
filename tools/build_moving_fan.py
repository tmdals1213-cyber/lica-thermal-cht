"""Build the explicit guarded moving-geometry API on an isolated native fan."""
from pathlib import Path
import argparse,json,os,sys,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from moving_fan_hooks import moving_state
from joint_fan_hooks import joint_state
from build_lica import FLAGS
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-build',type=Path,required=True);p.add_argument('--mass-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--joint-projection',action='store_true');a=p.parse_args()
    base=a.from_build.resolve();out=a.output.resolve();mass=a.mass_build.resolve();meta=json.loads((base/'live_provenance.json').read_text(encoding='utf-8'));mm=json.loads((mass/'provenance.json').read_text(encoding='utf-8'))
    for n,h in meta['compiled_source_sha256'].items():
        if sha(base/(n+'.f90'))!=h:raise ValueError('Archived fan source differs: '+n)
    if sha(mass/'pressure_projection.f90')!=mm['compiled_source_sha256']['pressure_projection']:raise ValueError('Moving pressure source differs')
    shutil.copytree(base,out);state=moving_state((base/'fan_lowmach_state.f90').read_text(encoding='utf-8'))
    if a.joint_projection:
        state=joint_state(state)
        # Original pre-correction force diagnostics do not represent the
        # simultaneous distributed IBM reaction. Do not emit them as results.
        api=(out/'fan_live_density_api.f90').read_text(encoding='utf-8')
        api=api.replace('IF (IBMON.NE.0) CALL DRAGLIFT','IF (IBMON.NE.0.AND..NOT.CUT_MODE) CALL DRAGLIFT')
        if api.count('CALL TIMESTAMP ( )')!=2:raise ValueError('Expected exactly the two native diagnostic timestamps')
        # A small isolated process probe reproduced Windows 0xC0000409 inside
        # this legacy formatted timestamp, before any CFD initialization. Host
        # process receipts provide wall-clock identity; no physical clock or
        # numerical routine is changed by omitting this cosmetic native output.
        api=api.replace('CALL TIMESTAMP ( )','CONTINUE ! Host records wall-clock timestamps; native formatted timestamp omitted')
        (out/'fan_live_density_api.f90').write_text(api,encoding='utf-8')
    (out/'fan_lowmach_state.f90').write_text(state,encoding='utf-8')
    shutil.copy2(mass/'pressure_projection.f90',out/'pressure_projection.f90')
    cfg=json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8'));compiler=cfg['compiler'];env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    commands=[]
    with (out/'moving_build.log').open('w',encoding='utf-8') as log:
        for n in ['pressure_projection','fan_lowmach_state','ambient_boundaries','fan_live_density_api']:
            command=[compiler,*FLAGS,'-fmax-stack-var-size=4096','-fcheck=bounds','-c',n+'.f90','-o',n+'.o'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        names=list(meta['compiled_source_sha256']);command=[compiler,'-fopenmp','-shared',*[n+'.o' for n in names],'-o','fan_live.dll'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    result=dict(meta,base_density_build=str(base),moving_mass_build=str(mass),commands=commands,dll_sha256=sha(out/'fan_live.dll'),compiled_source_sha256={n:sha(out/(n+'.f90')) for n in names},moving_geometry_API=True,moving_geometry_API_version=2,density_diagnostics=12,
                native_numerics='Original native physical rho*u predictor and moving IBM velocity forcing; separate guarded cut-volume pressure mass projection with interval apertures and swept-solid GCL. Combined execution not yet accepted.',moving_geometry_verified=False)
    result['extension_source_sha256']=dict(meta['extension_source_sha256'],**{n:sha(ROOT/n) for n in ['tools/build_moving_fan.py','tools/moving_fan_hooks.py','tools/build_moving_mass.py','src/fan_cut_diagnostics.inc']})
    if a.joint_projection:
        result.update(joint_projection_API=True,joint_force_diagnostics_supported=False,joint_pressure_form='total_physical_pressure_from_pressure_free_predictor',native_formatted_timestamp_disabled=True)
        result['extension_source_sha256']['tools/joint_fan_hooks.py']=sha(ROOT/'tools/joint_fan_hooks.py')
    atomic_json(out/'live_provenance.json',result);print(out/'fan_live.dll')


if __name__=='__main__':main()
