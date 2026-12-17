"""Isolated moving-volume extension of the original-IBM low-Mach state.

The fixed-crop entry point and guard stay intact. A separate explicit API
requires OLD/NEW fluid fractions, interval apertures and independently checked
solid swept volumes before any moving-domain density trial can run.
"""
from build_native_solid import replace_once
from pathlib import Path


def moving_state(source):
    s=source.replace('trial_dt,last_residual(10)','trial_dt,last_residual(12)').replace('diagnostics(10)','diagnostics(12)')
    # The replacement above changes only the diagnostics declaration and the
    # independent IBM audit argument: keep that audit in slots 9 and 10.
    s=s.replace('audit_current_constraints(diagnostics(9),diagnostics(12))','audit_current_constraints(diagnostics(9),diagnostics(10))')
    s=replace_once(s,' logical::density_configured=', ''' logical::cut_mode=.false.,cut_ready=.false.
 real(c_double),allocatable::cut_accepted(:,:,:),cut_old(:,:,:),cut_new(:,:,:),cut_bx(:,:,:),cut_by(:,:,:),cut_bz(:,:,:),cut_ox(:,:,:),cut_oy(:,:,:),cut_oz(:,:,:)
 integer(c_int),allocatable::cut_active(:)
 real(c_double)::cut_gcl_relative=0d0
 logical::cut_dump_enabled=.false.
 real(c_double),allocatable::cut_unforced(:)
 logical::density_configured=''')
    s=replace_once(s,'  begin_rho=lm_rho','  if(cut_mode)then\n   cut_old=cut_accepted;cut_ready=.false.\n  endif\n  begin_rho=lm_rho')
    s=replace_once(s,'  U=pu;V=pv;W=pw;P=pressure_guess;lm_rho=target;call fan_density_refresh()', '''  if(cut_mode.and..not.cut_ready)then
   info=-11;return
  endif
  U=pu;V=pv;W=pw;P=pressure_guess;lm_rho=target
  ! Incoming reservoir density follows the preceding converged-velocity
  ! iterate, not the frozen predictor sign. Its final consistency is audited.
  if(cut_mode.and.have_iterate)then
   U(1,1:N2M,1:N3M)=iterate_u(1,1:N2M,1:N3M)
   U(N1,1:N2M,1:N3M)=iterate_u(N1,1:N2M,1:N3M)
  endif
  call fan_density_refresh()''')
    s=replace_once(s,'  call DIVGS(trial_rhs);pq=QMASS','  call DIVGS(trial_rhs);pq=QMASS\n  if(cut_mode)pq=0 ! Physical cut-volume mass replaces the fictitious-domain continuity source; actual IBM velocity forcing remains.')
    s=replace_once(s,'  RHS1=0;FCVAVG=0;call RHS_IBM()','  call fan_cut_save_unforced()\n  RHS1=0;FCVAVG=0;call RHS_IBM()')
    s=replace_once(s,'  call DIVGS(trial_rhs);pq=QMASS','  call fan_cut_dump_constraints()\n  call DIVGS(trial_rhs);pq=QMASS')
    s=replace_once(s,'  mass_rate=reshape((lm_rho-begin_rho)/trial_dt-pq,[N1M*N2M*N3M]);boundary=0', '''  if(cut_mode)then
   mx=mx*cut_bx+lm_rx*cut_ox;my=my*cut_by+lm_ry*cut_oy;mz=mz*cut_bz+lm_rz*cut_oz
   mass_rate=reshape((cut_new*lm_rho-cut_old*begin_rho)/trial_dt,[N1M*N2M*N3M])
  else
   mass_rate=reshape((lm_rho-begin_rho)/trial_dt-pq,[N1M*N2M*N3M])
  endif
  boundary=0''')
    start=s.index('  call project_grid(');end=s.index('mass_rate=mass_rate)',start)+len('mass_rate=mass_rate)');call=s[start:end]
    cut_call=call.replace('mass_rate=mass_rate)','fluid=cut_active,mass_rate=mass_rate,beta_x=cut_bx,beta_y=cut_by,beta_z=cut_bz)')
    s=s[:start]+'  if(cut_mode)then\n'+cut_call+'\n  else\n'+call+'\n  endif'+s[end:]
    s=replace_once(s,'  U(1:N1,1:N2M,1:N3M)=mx/lm_rx;V(1:N1M,1:N2,1:N3M)=my/lm_ry;W(1:N1M,1:N2M,1:N3)=mz/lm_rz', '''  if(cut_mode)then
   where(cut_bx>0)U(1:N1,1:N2M,1:N3M)=(mx/lm_rx-cut_ox)/max(cut_bx,tiny(1d0))
   where(cut_by>0)V(1:N1M,1:N2,1:N3M)=(my/lm_ry-cut_oy)/max(cut_by,tiny(1d0))
   where(cut_bz>0)W(1:N1M,1:N2M,1:N3)=(mz/lm_rz-cut_oz)/max(cut_bz,tiny(1d0))
  else
   U(1:N1,1:N2M,1:N3M)=mx/lm_rx;V(1:N1M,1:N2,1:N3M)=my/lm_ry;W(1:N1M,1:N2M,1:N3)=mz/lm_rz
  endif''')
    s=s.replace('(lm_rho(i,j,k)-begin_rho(i,j,k))/trial_dt','physical_storage_rate(i,j,k)')
    s=replace_once(s,'  last_residual=diagnostics','''  if(cut_mode)then
   do k=1,N3M
    do j=1,N2M
     scale=merge(1d0,lm_rho(1,j,k),U(1,j,k)>0)
     diagnostics(11)=max(diagnostics(11),abs(lm_rx(1,j,k)-scale)*density_reference_si)
     scale=merge(1d0,lm_rho(N1M,j,k),U(N1,j,k)<0)
     diagnostics(11)=max(diagnostics(11),abs(lm_rx(N1,j,k)-scale)*density_reference_si)
    enddo
   enddo
   diagnostics(12)=cut_gcl_relative
  endif
  last_residual=diagnostics''')
    start=s.index(' real(c_double) function mass_divergence(');end=s.index('\n end function',start);part=s[start:end]
    begin=part.index('  value=');normal=part[begin:]
    cut=normal
    for name,velocity,beta,offset,locations in [('lm_rx','U','cut_bx','cut_ox',['i+1,j,k','i,j,k']),('lm_ry','V','cut_by','cut_oy',['i,j+1,k','i,j,k']),('lm_rz','W','cut_bz','cut_oz',['i,j,k+1','i,j,k'])]:
        for loc in locations:cut=cut.replace(f'{name}({loc})*{velocity}({loc})',f'{name}({loc})*({beta}({loc})*{velocity}({loc})+{offset}({loc}))')
    s=s[:start]+part[:begin]+'  if(cut_mode)then\n'+cut+'\n  else\n'+normal+'\n  endif'+s[end:]
    s=replace_once(s,'  cell_density=lm_rho*density_reference_si','  if(cut_mode)then\n   mx=mx*cut_bx+lm_rx*cut_ox*density_reference_si*reference_speed\n   my=my*cut_by+lm_ry*cut_oy*density_reference_si*reference_speed\n   mz=mz*cut_bz+lm_rz*cut_oz*density_reference_si*reference_speed\n  endif\n  cell_density=lm_rho*density_reference_si')
    s=replace_once(s,'  density_pending=.false.','''  if(cut_mode)then
   if(.not.cut_ready.or.last_residual(1)>1d-5.or.last_residual(11)>1d-12)error stop 'Moving mass/opening consistency failed before commit'
   cut_accepted=cut_new
   open(newunit=unit,file='fan_cut_geometry_restart.bin',access='stream',form='unformatted',status='replace')
   write(unit)'FANCUT01',[N1M,N2M,N3M],TIME*reference_time,cut_accepted
   close(unit)
  endif
  density_pending=.false.''')
    helpers='''
 real(c_double) function physical_storage_rate(i,j,k)result(value)
  integer,intent(in)::i,j,k
  if(cut_mode)then
   value=(cut_new(i,j,k)*lm_rho(i,j,k)-cut_old(i,j,k)*begin_rho(i,j,k))/trial_dt
  else
   value=(lm_rho(i,j,k)-begin_rho(i,j,k))/trial_dt
  endif
 end function

 subroutine fan_moving_enable(alpha,info) bind(C)
  real(c_double),intent(in)::alpha(N1M,N2M,N3M)
  integer(c_int),intent(out)::info
  info=0
  if(cut_mode.or.density_pending.or..not.all(ieee_is_finite(alpha)).or.any(alpha<0).or.any(alpha>1d0+1d-12))then
   info=-1;return
  endif
  allocate(cut_accepted(N1M,N2M,N3M),cut_old(N1M,N2M,N3M),cut_new(N1M,N2M,N3M), &
    cut_bx(N1,N2M,N3M),cut_by(N1M,N2,N3M),cut_bz(N1M,N2M,N3),cut_active(N1M*N2M*N3M), &
    cut_ox(N1,N2M,N3M),cut_oy(N1M,N2,N3M),cut_oz(N1M,N2M,N3))
  cut_accepted=alpha;cut_old=alpha;cut_new=alpha;cut_bx=0;cut_by=0;cut_bz=0
  thermal_allowed=merge(1_c_int,0_c_int,alpha>0);density_configured=.true.;cut_mode=.true.;cut_ready=.false.
 end subroutine

 subroutine fan_moving_interval(alpha_old,alpha_new,bx,by,bz,sx,sy,sz,ox,oy,oz,start_si,end_si,info) bind(C)
  real(c_double),intent(in)::alpha_old(N1M,N2M,N3M),alpha_new(N1M,N2M,N3M), &
   bx(N1,N2M,N3M),by(N1M,N2,N3M),bz(N1M,N2M,N3),sx(N1,N2M,N3M),sy(N1M,N2,N3M),sz(N1M,N2M,N3), &
   ox(N1,N2M,N3M),oy(N1M,N2,N3M),oz(N1M,N2M,N3)
  real(c_double),value::start_si,end_si
  integer(c_int),intent(out)::info
  integer::i,j,k
  real(c_double)::volume,defect,area_time_velocity
  logical::active(N1M,N2M,N3M)
  info=0
  if(.not.cut_mode.or..not.density_pending.or.cut_ready)then
   info=-1;return
  endif
  if(.not.all(ieee_is_finite(alpha_old)).or..not.all(ieee_is_finite(alpha_new)).or. &
     .not.all(ieee_is_finite(bx)).or..not.all(ieee_is_finite(by)).or..not.all(ieee_is_finite(bz)).or. &
     .not.all(ieee_is_finite(sx)).or..not.all(ieee_is_finite(sy)).or..not.all(ieee_is_finite(sz)).or. &
     .not.all(ieee_is_finite(ox)).or..not.all(ieee_is_finite(oy)).or..not.all(ieee_is_finite(oz)))then
   info=-2;return
  endif
  if(minval(alpha_new)<0.or.maxval(alpha_new)>1d0+1d-12.or.minval(bx)<0.or.minval(by)<0.or.minval(bz)<0.or. &
     maxval(bx)>1d0+1d-12.or.maxval(by)>1d0+1d-12.or.maxval(bz)>1d0+1d-12.or.maxval(abs(alpha_old-cut_old))>1d-12)then
   info=-3;return
  endif
  if(abs(end_si-TIME*reference_time)>1d-12.or.abs(end_si-start_si-trial_dt*reference_time)>1d-12)then
   info=-4;return
  endif
  cut_gcl_relative=0
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     volume=(X(i+1)-X(i))*(Y(j+1)-Y(j))*(Z(k+1)-Z(k))*physical_diameter**3
     defect=(alpha_new(i,j,k)-alpha_old(i,j,k))*volume &
      -(sx(i+1,j,k)-sx(i,j,k)+sy(i,j+1,k)-sy(i,j,k)+sz(i,j,k+1)-sz(i,j,k))
     cut_gcl_relative=max(cut_gcl_relative,abs(defect)/volume)
    enddo
   enddo
  enddo
  if(cut_gcl_relative>1d-9)then
   info=-5;return
  endif
  cut_new=alpha_new;cut_bx=bx;cut_by=by;cut_bz=bz
  do k=1,N3M
   do j=1,N2M
    area_time_velocity=(Y(j+1)-Y(j))*(Z(k+1)-Z(k))*physical_diameter**2*(end_si-start_si)*reference_speed
    cut_ox(:,j,k)=ox(:,j,k)/area_time_velocity
   enddo
   do i=1,N1M
    area_time_velocity=(X(i+1)-X(i))*(Z(k+1)-Z(k))*physical_diameter**2*(end_si-start_si)*reference_speed
    cut_oy(i,:,k)=oy(i,:,k)/area_time_velocity
   enddo
  enddo
  do j=1,N2M
   do i=1,N1M
    area_time_velocity=(X(i+1)-X(i))*(Y(j+1)-Y(j))*physical_diameter**2*(end_si-start_si)*reference_speed
    cut_oz(i,j,:)=oz(i,j,:)/area_time_velocity
   enddo
  enddo
  if(any(abs(cut_ox)>1d-12.and.bx==0).or.any(abs(cut_oy)>1d-12.and.by==0).or.any(abs(cut_oz)>1d-12.and.bz==0))then
   info=-6;return
  endif
  active=alpha_old+alpha_new>0
  active=active.or.bx(1:N1M,:,:)+bx(2:N1,:,:)>0.or.by(:,1:N2M,:)+by(:,2:N2,:)>0.or.bz(:,:,1:N3M)+bz(:,:,2:N3)>0
  cut_active=reshape(merge(1_c_int,0_c_int,active),[N1M*N2M*N3M])
  thermal_allowed=merge(1_c_int,0_c_int,active);cut_ready=.true.
 end subroutine
'''
    diagnostic=(Path(__file__).resolve().parents[1]/'src/fan_cut_diagnostics.inc').read_text(encoding='utf-8')
    return replace_once(s,'end module',helpers+diagnostic+'\nend module')
