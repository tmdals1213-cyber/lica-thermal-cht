"""Isolated original-LICA build with explicit whole-cell geometry hooks.

Only the copied momentum stencil reads/ADI rows and extension bridges are
patched. The source package is never edited; every compiled file is archived.
"""
from pathlib import Path
import hashlib,re,subprocess
from build_lica import FLAGS
from run_native_channel import extract,ROUTINES
from lica_thermal.runner import atomic_json
ROOT=Path(__file__).resolve().parents[1]


def replace_once(s,old,new):
    if s.count(old)!=1:raise ValueError(f'Native hook source changed: {old[:100]}')
    return s.replace(old,new,1)


def routine_patch(s,name,fn):
    start=re.search(r'(?im)^\s*subroutine\s+'+name+r'\b',s)
    if start is None:raise ValueError(name)
    end=re.search(r'(?im)^\s*end\s*$',s[start.end():]);stop=start.end()+end.end()
    return s[:start.start()]+fn(s[start.start():stop])+s[stop:]


def operators(s):
    def rhs(text):
        text=replace_once(text,'       USE MOD_COMMON','       USE MOD_COMMON\n       USE LICA_SOLID_GEOMETRY, ONLY: SOLID_SAMPLE')
        markers=[text.index('!-----RHS1 calculation for '+c+' momentum') for c in 'uvw']+[len(text)]
        parts=[text[:markers[0]]]
        for number,c in enumerate('UVW',1):
            piece=text[markers[number-1]:markers[number]]
            pattern=r'\b'+c+r'\((I(?:[+-]1)?),(J(?:[+-]1)?),(K(?:[+-]1)?)\)'
            piece=re.sub(pattern,lambda m:f'SOLID_SAMPLE({number},{m[1]},{m[2]},{m[3]},I,J,K)',piece)
            parts.append(piece)
        return ''.join(parts)
    s=routine_patch(s,'RHS',rhs)
    for component,name in enumerate(('LHSU','LHSV','LHSW'),1):
        def lhs(text,c=component):
            text=replace_once(text,'       USE MOD_COMMON','       USE MOD_COMMON\n       USE LICA_SOLID_GEOMETRY, ONLY: SOLID_ADI_ROW')
            for axis,letter,indices in [(3,'K','I,K'),(2,'J','I,J'),(1,'I','J,I')]:
                pattern=r'(?m)^\s*G'+letter+r'\('+indices+r'\)=ACOEFI\*[^\n]+$'
                matches=list(re.finditer(pattern,text))
                if len(matches)!=1:raise ValueError('ADI hook ambiguity '+name+letter)
                m=matches[0];call=f'\n      CALL SOLID_ADI_ROW({c},{axis},I,J,K,A{letter}({indices}),B{letter}({indices}),C{letter}({indices}),G{letter}({indices}))'
                text=text[:m.end()]+call+text[m.end():]
            return text
        s=routine_patch(s,name,lhs)
    def wrapper(text):
        text=replace_once(text,'       USE MOD_COMMON','       USE MOD_COMMON\n       USE LICA_SOLID_GEOMETRY, ONLY: SOLID_RHS_ZERO')
        return replace_once(text,'       CALL RHS\n','       CALL RHS\n       CALL SOLID_RHS_ZERO()\n')
    return routine_patch(s,'RHSNLHS',wrapper)


def open_bridge(s):
    s=replace_once(s,' use iso_c_binding',' use iso_c_binding\n use lica_solid_geometry,only:solid_geometry_active,fluid_mask,solid_enforce')
    s=replace_once(s,'use pressure_projection,only:project_velocity','use pressure_projection,only:project_velocity,project_masked_velocity')
    start=s.index('   call project_velocity(');end=s.index('iterations,info)',start)+len('iterations,info)');call=s[start:end]
    masked=call.replace('call project_velocity(','call project_masked_velocity(').replace('iterations,info)','iterations,info,fluid_mask)')
    s=s[:start]+'   if(solid_geometry_active)then\n'+masked+'\n   else\n'+call+'\n   endif'+s[end:]
    return replace_once(s,'  W(:,:,0)=W(:,:,N3M);W(:,:,N3)=W(:,:,1)\n end subroutine',
                        '  W(:,:,0)=W(:,:,N3M);W(:,:,N3)=W(:,:,1)\n  call solid_enforce()\n end subroutine')


def rans_bridge(s):
    s=replace_once(s,' use iso_c_binding',' use iso_c_binding\n use lica_solid_geometry,only:solid_geometry_active,fluid_mask,wall_distance,solid_scalar_gradient,solid_edge_viscosity')
    s=replace_once(s,'use scalar_transport,only:fv_scalar_step,fv_scalar_step_profiles','use scalar_transport,only:fv_scalar_step,fv_scalar_step_profiles,fv_scalar_step_masked')
    s=replace_once(s,'  tke=1d-6;omega=1d0;active=.true.','  if(solid_geometry_active)distance=wall_distance\n  tke=1d-6;omega=1d0;active=.true.')
    pos=s.index('\n end subroutine',s.index(' subroutine rans_channel_closure'))
    s=s[:pos]+'\n  call solid_edge_viscosity()'+s[pos:]
    s=replace_once(s,"  if(any(newk<=0).or.any(neww<=0))error stop 'Nonpositive RANS result; no silent clipping'",
        "  if(solid_geometry_active)then\n   if(any(newk<=0.and.fluid_mask==1).or.any(neww<=0.and.fluid_mask==1))error stop 'Nonpositive fluid RANS result'\n  else\n   if(any(newk<=0).or.any(neww<=0))error stop 'Nonpositive RANS result; no silent clipping'\n  endif")
    s=replace_once(s,'  real(c_double),allocatable::values(:),boundary_diff(:)','  real(c_double),allocatable::values(:),boundary_diff(:),internal_values(:,:)')
    s=replace_once(s,'  integer::nb,j,k,offset','  integer::nb,i,j,k,offset,n,a,loc(3)')
    point=s.index('  call fv_scalar_step_profiles(',s.index(' subroutine open_scalar_step'))
    new='''  if(solid_geometry_active)then
   allocate(internal_values(6,nc));internal_values=0
   if(all(wall>0))then
    do k=1,N3M
     do j=1,N2M
      do i=1,N1M
       n=cell(i,j,k);loc=[i,j,k]
       do a=1,3
        internal_values(2*a-1:2*a,n)=60d0*viscosity/(.075d0*(.5d0*width(a,loc(a)))**2)
       enddo
      enddo
     enddo
    enddo
   endif
   call fv_scalar_step_masked(dims(1),dims(2),dims(3),ex,ey,ez,[0_c_int,0_c_int,1_c_int], &
       kind,values,boundary_diff,vx,vy,vz,diff,source,loss,dt_si,field,1d-10,10000_c_int, &
       limit,flux,linear,iterations,info,fluid_mask,internal_values,nu_array)
   return
  endif
'''
    s=s[:point]+new+s[point:]
    marker='  shape3=dims\n  if(IPX==0.and..not.present(inlet))'
    s=replace_once(s,marker,'  if(solid_geometry_active)then\n   call solid_scalar_gradient(field,wall,gradient,inlet,outlet)\n   return\n  endif\n'+marker)
    return s


def program(s):
    s=replace_once(s,' use mod_common',' use mod_common\n use lica_solid_geometry,only:solid_initialize,solid_geometry_active,fluid_mask')
    s=replace_once(s," gridfile='grid.dat';call GEOM;call ALLO_ARRAY"," gridfile='grid.dat';call GEOM;call ALLO_ARRAY\n call solid_initialize(.02d0,nu_si)")
    s=replace_once(s,'n=cell(i,j,k);tke(n)=fk*in_k(j,k);omega(n)=fw*in_w(j,k)',
        'n=cell(i,j,k);tke(n)=fk*in_k(j,k);omega(n)=fw*in_w(j,k)\n    if(solid_geometry_active)then\n     if(fluid_mask(n)==0)then\n      tke(n)=0;omega(n)=1\n     endif\n    endif')
    first=s.index(' allocate(probe(nc)');last=s.index(" if(gerror>1d-9)error stop 'Open SST quadratic x-gradient check failed'")+len(" if(gerror>1d-9)error stop 'Open SST quadratic x-gradient check failed'")
    s=s[:first]+' if(.not.solid_geometry_active)then\n'+s[first:last]+'\n endif'+s[last:]
    s=replace_once(s,'minval(tke),minval(omega),projection_refinement_count','minval(tke,mask=fluid_mask==1),minval(omega,mask=fluid_mask==1),projection_refinement_count')
    return s


def build_solid(source,compiler,folder,env,shape,customize=None):
    folder.mkdir();original=source/'src';nx,ny,nz=shape
    common=(original/'mod_common.f90').read_text(encoding='utf-8')
    common,n=re.subn(r'M1\s*=\s*105,M2\s*=\s*97,M3\s*=\s*97',f'M1 = {nx+1},M2 = {ny+1},M3 = {nz+1}',common,count=1)
    if n!=1:raise ValueError('Original allocation declaration changed')
    files={'mod_common':common,'mod_flowarray':(original/'mod_flowarray.f90').read_text(encoding='utf-8')}
    notice='! Original LICA copyright Haecheon Choi 2017; noncommercial use with copyrighted mark.\n! Isolated stationary whole-cell geometry hooks; original source package unchanged.\n'
    files['lica_operators']=notice+operators(extract((original/'lica.f90').read_text(encoding='utf-8'),ROUTINES))
    files['lica_stress_operators']=notice+extract((original/'lica_sgs.f90').read_text(encoding='utf-8'),['NUTINTERPOL','RHSSGS'])
    files['pressure_field']='module mod_ibm_pressure_neumann\nimplicit none\nreal*8,allocatable::pressure_gradient(:,:,:,:)\nend module\n'
    for name in ('thermal_core','pressure_projection','scalar_transport','sst2003m_core','lica_solid_geometry'):
        files[name]=(ROOT/'src'/f'{name}.f90').read_text(encoding='utf-8')
    files['lica_open_channel']=open_bridge((ROOT/'src/lica_open_channel.f90').read_text(encoding='utf-8'))
    files['lica_rans_channel']=rans_bridge((ROOT/'src/lica_rans_channel.f90').read_text(encoding='utf-8'))
    helpers='subroutine CONVBC'+(ROOT/'src/benchmarks/open_channel_native.f90').read_text(encoding='utf-8').split('\nsubroutine CONVBC',1)[1]
    helpers=re.sub(r'(?is)subroutine RHSSGS\b.*?end subroutine','',helpers)
    files['open_sst_native']=program((ROOT/'src/benchmarks/open_sst_native.f90').read_text(encoding='utf-8'))+'\n'+helpers
    names=['mod_common','mod_flowarray','pressure_field','thermal_core','pressure_projection','scalar_transport','sst2003m_core','lica_solid_geometry','lica_open_channel','lica_rans_channel','lica_operators','lica_stress_operators','open_sst_native']
    if customize is not None:customize(files,names)
    for name,text in files.items():(folder/f'{name}.f90').write_text(text,encoding='utf-8')
    with (folder/'build.log').open('w',encoding='utf-8') as log:
        for name in names:
            subprocess.run([compiler,*FLAGS,'-fmax-stack-var-size=1048576','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        exe=folder/'native_solid_sst.exe'
        subprocess.run([compiler,'-fopenmp','-Wl,--stack,134217728',*[n+'.o' for n in names],'-o',str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    atomic_json(folder/'provenance.json',dict(original_source_sha256={n:hashlib.sha256((original/f'{n}.f90').read_bytes()).hexdigest() for n in ('mod_common','mod_flowarray','lica','lica_sgs')},
        compiled_source_sha256={n:hashlib.sha256((folder/f'{n}.f90').read_bytes()).hexdigest() for n in names},
        hook_generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Original LICA momentum and stress routines with per-stencil wall ghosts and eliminated ADI rows; masked pressure and SST transport. Whole-cell stationary geometry, not cut-cell IBM.'))
    return exe
