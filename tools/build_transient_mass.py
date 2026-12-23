"""Isolate the existing native pressure solver and add density-storage residuals."""
from pathlib import Path
import argparse,json,os,subprocess,sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def once(s,a,b):
    if s.count(a)!=1:raise ValueError('Transient pressure source anchor changed: '+a[:90])
    return s.replace(a,b,1)


def build(out):
    compiler=os.environ.get('LICA_FC') or json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8'))['compiler']
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    s=(ROOT/'src/pressure_projection.f90').read_text(encoding='utf-8')
    start=s.index(' subroutine project_grid(');end=s.index('\n end subroutine',start)+len('\n end subroutine')
    part=s[start:end]
    part=once(part,'iterations,info,fluid)','iterations,info,fluid,mass_rate)')
    part=once(part,'  logical,allocatable::active(:)','  real(c_double),intent(in),optional::mass_rate(nx*ny*nz)\n  logical,allocatable::active(:)')
    part=once(part,'  scale=max(maxval(abs(vx))','  if(present(mass_rate))then\n   if(.not.all(ieee_is_finite(mass_rate)))then\n    info=-9;return\n   endif\n  endif\n  scale=max(maxval(abs(vx))')
    part=once(part,'     net=volume(c)*divergence(i,j,k);rhs(c)=-rho*net/dt',
        '     net=volume(c)*divergence(i,j,k)\n     if(present(mass_rate))net=net+volume(c)*mass_rate(c)\n     rhs(c)=-rho*net/dt')
    part=once(part,'     net=divergence(i,j,k);div_after=max(div_after,abs(net));net_after=net_after+net*volume(index_of(i,j,k))',
        '     net=divergence(i,j,k)\n     if(present(mass_rate))net=net+mass_rate(index_of(i,j,k))\n     div_after=max(div_after,abs(net));net_after=net_after+net*volume(index_of(i,j,k))')
    s=s[:start]+part+s[end:]
    (out/'pressure_projection.f90').write_text(s,encoding='utf-8')
    for name in ['thermal_core','transient_mass_bridge']:(out/(name+'.f90')).write_text((ROOT/'src'/(name+'.f90')).read_text(encoding='utf-8'),encoding='utf-8')
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','');env['OMP_NUM_THREADS']='2'
    cmd=[compiler,*(['-fPIC'] if os.name!='nt' else []),'-O2','-fopenmp','-ffree-line-length-none','-fcheck=bounds','-shared','thermal_core.f90','pressure_projection.f90','transient_mass_bridge.f90','-o','transient_mass.dll']
    with (out/'build.log').open('w') as log:subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    atomic_json(out/'provenance.json',dict(source_sha256={n:sha(ROOT/n) for n in ['src/pressure_projection.f90','src/thermal_core.f90','src/transient_mass_bridge.f90','tools/build_transient_mass.py']},
        compiled_source_sha256={n:sha(out/(n+'.f90')) for n in ['thermal_core','pressure_projection','transient_mass_bridge']},runtime_dir=str(Path(compiler).parent),command=cmd,
        scope='Native mass-continuity projection with physical density storage on a fixed whole-cell mask. No native momentum/energy/moving-body coupling is claimed by this component.'))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(build(a.output))
