"""Isolated steady variable-density extension of original LICA operators.

The original ADI is retained as a pseudo-time preconditioner. This build is
steady-only: its pseudo-time history is not a physical heating transient.
"""
from pathlib import Path
import re
from density_momentum_hooks import momentum
from build_native_solid import build_solid,replace_once,routine_patch
ROOT=Path(__file__).resolve().parents[1]


def customize(files,names):
    files['lica_lowmach_state']=(ROOT/'src/lica_lowmach_state.f90').read_text(encoding='utf-8')
    names.insert(names.index('lica_open_channel'),'lica_lowmach_state')
    # The represented wall distance is unchanged; local molecular nu supplies
    # the omega prescription at both internal walls and external y walls.
    s=files['lica_solid_geometry']
    s=replace_once(s,'subroutine solid_scalar_gradient(field,wall,gradient,inlet,outlet)',
        'subroutine solid_scalar_gradient(field,wall,gradient,inlet,outlet,local_nu)')
    s=replace_once(s,'  logical::omega_field','  real(c_double),intent(in),optional::local_nu(:)\n  real(c_double)::wall_nu\n  logical::omega_field')
    s=replace_once(s,'     loc=[i,j,k]\n     do axis=1,3','     loc=[i,j,k];wall_nu=solid_viscosity\n     if(present(local_nu))wall_nu=local_nu(n)\n     do axis=1,3')
    s=s.replace('value(side)=60d0*solid_viscosity/','value(side)=60d0*wall_nu/')
    s=replace_once(s,'        value(side)=wall(side)','        value(side)=wall(side)\n        if(omega_field)value(side)=60d0*wall_nu/(.075d0*d(side)**2)')
    files['lica_solid_geometry']=s

    s=files['lica_open_channel']
    s=replace_once(s,' use iso_c_binding',' use iso_c_binding\n use lica_lowmach_state,only:lm_rx,lm_ry,lm_rz')
    s=replace_once(s,'  if(predictor)U(N1,:,:)=U(N1M,:,:)',
        '  if(predictor)then\n   do k=1,N3M\n    do j=1,N2M\n     U(N1,j,k)=U(N1M,j,k)*lm_rx(N1M,j,k)/lm_rx(N1,j,k)\n    enddo\n   enddo\n  endif')
    for c,v,rr in [(1,'vx','lm_rx'),(2,'vy','lm_ry'),(3,'vz','lm_rz')]:
        s=re.sub(r'(?m)^(  '+v+r'=[^\n]+\*speed_scale)$',r'\1*'+rr,s)
        s=s.replace('density_si,'+('vx,vy,vz'),'1d0,vx,vy,vz')
        s=s.replace('='+v+'/speed_scale','='+v+'/speed_scale/'+rr)
        pattern=r'(?m)^(     (?:if\([^\n]+\))?pressure_gradient\(i,j,k,'+str(c)+r'\)=[^\n]+)$'
        s,n=re.subn(pattern,r'\1*density_si/'+rr+'(i,j,k)',s)
        if n!=1:raise ValueError('Low-Mach pressure-gradient hook '+str(c))
    s=s.replace('if(after<=1d-9)','if(after<=1d-9*density_si)').replace('if(after>1d-7)','if(after>1d-7*density_si)')
    s=s.replace('max_divergence=after;','max_divergence=after/density_si;')
    files['lica_open_channel']=s

    s=files['lica_rans_channel']
    s=replace_once(s,' use iso_c_binding',' use iso_c_binding\n use lica_lowmach_state,only:lm_rho,lm_nu,lm_rx,lm_ry,lm_rz,lm_mu,lm_reference_density')
    s=s.replace('fv_scalar_step_masked','fv_density_scalar_step')
    s=replace_once(s,'  rho_array=rho;nu_array=nu;prt_array=.9d0','  rho_array=lm_rho;nu_array=lm_nu;prt_array=.9d0')
    s=replace_once(s,'TNU(i,j,k)=closure(1,cell(i,j,k))/(length_scale*speed_scale)',
        'TNU(i,j,k)=closure(1,cell(i,j,k))*rho_array(cell(i,j,k))/(lm_reference_density*length_scale*speed_scale)')
    s=s.replace('solid_scalar_gradient(field,wall,gradient,inlet,outlet)','solid_scalar_gradient(field,wall,gradient,inlet,outlet,nu_array)')
    s=s.replace('internal_values(2*a-1:2*a,n)=60d0*viscosity/','internal_values(2*a-1:2*a,n)=60d0*nu_array(n)/')
    marker='   call fv_density_scalar_step('
    point=s.index(marker)
    s=s[:point]+'''   boundary_diff=lm_mu
   do k=1,N3M
    do j=1,N2M
     boundary_diff(j+N2M*(k-1))=diff(cell(1,j,k))*rho_array(cell(1,j,k))
     boundary_diff(N2M*N3M+j+N2M*(k-1))=0
    enddo
    if(all(wall>0))then
     do i=1,N1M
      n=2*N2M*N3M+i+N1M*(k-1)
      values(n)=60d0*nu_array(cell(i,1,k))/(.075d0*(.5d0*width(2,1))**2)
      values(n+N1M*N3M)=60d0*nu_array(cell(i,N2M,k))/(.075d0*(.5d0*width(2,N2M))**2)
     enddo
    endif
   enddo
'''+s[point:]
    s=replace_once(s,'       kind,values,boundary_diff,vx,vy,vz,diff,source,loss,dt_si,field,1d-10,10000_c_int, &',
        '       kind,values,boundary_diff,vx*lm_rx,vy*lm_ry,vz*lm_rz,diff*rho_array,source*rho_array,loss,dt_si,field,1d-10,10000_c_int, &')
    s=replace_once(s,'       limit,flux,linear,iterations,info,fluid_mask,internal_values,nu_array)',
        '       limit,flux,linear,iterations,info,fluid_mask,internal_values,nu_array*rho_array,rho_array,rho_array)')
    files['lica_rans_channel']=s

    files['lica_operators']=routine_patch(files['lica_operators'],'RHS',momentum)
    s=files['open_sst_native']
    s=replace_once(s,'program native_open_sst\n use mod_common','program native_open_sst\n use mod_common\n use lica_lowmach_state,only:lm_initialize,lm_rho')
    s=replace_once(s,' call solid_initialize(.02d0,nu_si)',' call solid_initialize(.02d0,nu_si)\n call lm_initialize(nu_si,rho_si)')
    s=replace_once(s," last_step=0;inquire(file='open_sst_checkpoint.bin',exist=restart_exists)",
        " inquire(file='initial_state.bin',exist=restart_exists)\n if(restart_exists)then\n  open(newunit=unit,file='initial_state.bin',access='stream',form='unformatted',status='old')\n  read(unit)U,V,W,p_si,tke,omega;close(unit)\n endif\n last_step=0;inquire(file='open_sst_checkpoint.bin',exist=restart_exists)")
    s=replace_once(s,'p_si(i,j,k)-2d0*rho_si*tke(n)/3d0','p_si(i,j,k)-2d0*lm_rho(n)*tke(n)/3d0')
    s=replace_once(s,' call open_boundaries(.false.);call rans_channel_closure()',
        ' call open_boundaries(.false.);call rans_channel_closure()\n DTCONST=DT;call open_project()')
    files['open_sst_native']=s


def build_lowmach(source,compiler,folder,env,shape):
    return build_solid(source,compiler,folder,env,shape,customize=customize)
