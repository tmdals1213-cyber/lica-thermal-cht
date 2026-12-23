"""Reuse the verified native mass kernel with shared moving-face apertures.

All changes are generated in a new isolated build. The old fixed-mask ABI and
running fan sources remain unchanged. This is a continuity component, not a
replacement for the native rotating momentum/IBM constraints.
"""
from pathlib import Path
import argparse,json,os,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def once(s,a,b):
    if s.count(a)!=1:raise ValueError('Moving pressure anchor changed: '+a[:100])
    return s.replace(a,b,1)


def build(base,out):
    base=Path(base).resolve();out=Path(out).resolve();receipt=json.loads((base/'provenance.json').read_text(encoding='utf-8'))
    for stem,digest in receipt['compiled_source_sha256'].items():
        if sha(base/(stem+'.f90'))!=digest:raise ValueError('Base native mass source differs from provenance')
    out.mkdir(parents=True,exist_ok=False)
    text=(base/'pressure_projection.f90').read_text(encoding='utf-8');start=text.index(' subroutine project_grid(');end=text.index('\n end subroutine',start)+len('\n end subroutine');part=text[start:end]
    part=once(part,'iterations,info,fluid,mass_rate)','iterations,info,fluid,mass_rate,beta_x,beta_y,beta_z)')
    part=once(part,'  logical,allocatable::active(:)','  real(c_double),intent(in),optional::beta_x(nx+1,ny,nz),beta_y(nx,ny+1,nz),beta_z(nx,ny,nz+1)\n  logical,allocatable::active(:)')
    check='''  if((present(beta_x).neqv.present(beta_y)).or.(present(beta_x).neqv.present(beta_z)))then
   info=-10;return
  endif
  if(present(beta_x))then
   if(.not.all(ieee_is_finite(beta_x)).or..not.all(ieee_is_finite(beta_y)).or..not.all(ieee_is_finite(beta_z)).or. &
      minval(beta_x)<0.or.minval(beta_y)<0.or.minval(beta_z)<0.or.maxval(beta_x)>1d0+1d-12.or.maxval(beta_y)>1d0+1d-12.or.maxval(beta_z)>1d0+1d-12)then
    info=-10;return
   endif
  endif
'''
    part=once(part,'  scale=max(maxval(abs(vx))',check+'  scale=max(maxval(abs(vx))')
    part=once(part,'has_dirichlet=.true.;weight=area/(.5d0*h(a));nb=boundary_index(a,s,i,j,k)',
              'has_dirichlet=.true.;weight=area*face_open(a,s,i,j,k)/(.5d0*h(a));nb=boundary_index(a,s,i,j,k)')
    part=once(part,'       weight=area/(.5d0*(h(a)+width(a,other(a))))',
              '       weight=area*face_open(a,s,i,j,k)/(.5d0*(h(a)+width(a,other(a))))\n       if(weight<=0)cycle')
    updates=0
    def correction(match):
        nonlocal updates
        updates+=1;name,indices=match.group(1),match.group(2);axis={'vx':1,'vy':2,'vz':3}[name]
        return f'{name}({indices})={name}({indices})-dt/rho*face_open({axis},-1,{indices})*'
    part=re.sub(r'(vx|vy|vz)\(([^()]+)\)=\1\(\2\)-dt/rho\*',correction,part)
    if updates!=12:raise ValueError(f'Expected 12 shared pressure/face updates, found {updates}')
    helper='''  real(c_double) function face_open(axis,side,ix,iy,iz)result(beta)
   integer,intent(in)::axis,side,ix,iy,iz
   integer::offset
   beta=1d0
   if(.not.present(beta_x))return
   offset=(side+1)/2
   select case(axis)
   case(1);beta=beta_x(ix+offset,iy,iz)
   case(2);beta=beta_y(ix,iy+offset,iz)
   case(3);beta=beta_z(ix,iy,iz+offset)
   end select
  end function
'''
    part=once(part,' contains\n  subroutine block_solid_faces()', ' contains\n'+helper+'  subroutine block_solid_faces()')
    (out/'pressure_projection.f90').write_text(text[:start]+part+text[end:],encoding='utf-8')
    (out/'thermal_core.f90').write_text((base/'thermal_core.f90').read_text(encoding='utf-8'),encoding='utf-8')
    bridge=(ROOT/'src/transient_mass_bridge.f90').read_text(encoding='utf-8').replace('transient_mass_bridge','moving_mass_bridge').replace('project_transient_mass','project_moving_mass')
    bridge=once(bridge,'iterations,info,fluid,mass_rate) bind(C)','iterations,info,fluid,mass_rate,beta_x,beta_y,beta_z) bind(C)')
    bridge=once(bridge,'  integer(c_int),intent(in)::periodic(3)', '  real(c_double),intent(in)::beta_x(nx+1,ny,nz),beta_y(nx,ny+1,nz),beta_z(nx,ny,nz+1)\n  integer(c_int),intent(in)::periodic(3)')
    bridge=once(bridge,'iterations,info,fluid,mass_rate)\n','iterations,info,fluid,mass_rate,beta_x,beta_y,beta_z)\n')
    (out/'moving_mass_bridge.f90').write_text(bridge,encoding='utf-8')
    compiler=os.environ.get('LICA_FC') or json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8'))['compiler'];env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    cmd=[compiler,*(['-fPIC'] if os.name!='nt' else []),'-O2','-fopenmp','-ffree-line-length-none','-fcheck=bounds','-shared','thermal_core.f90','pressure_projection.f90','moving_mass_bridge.f90','-o','moving_mass.dll']
    with (out/'build.log').open('w',encoding='utf-8') as log:subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    atomic_json(out/'provenance.json',dict(base_build=str(base),base_provenance_sha256=sha(base/'provenance.json'),source_sha256={s:sha(ROOT/s) for s in ['tools/build_moving_mass.py','src/transient_mass_bridge.f90']},compiled_source_sha256={n:sha(out/(n+'.f90')) for n in ['pressure_projection','thermal_core','moving_mass_bridge']},runtime_dir=str(Path(compiler).parent),dll_sha256=sha(out/'moving_mass.dll'),command=cmd,
        scope='Existing native density-storage projection with the same shared aperture in pressure coefficients and face mass correction. Time-averaged moving volumes/apertures supplied externally. No rotating momentum or IBM constraint coupling in this component.'))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();print(build(a.from_build,a.output))
