! Low-Mach state for the full original moving-IBM rotor.
! Density may vary only in an explicitly configured stationary downstream
! thermal region. The swept rotor remains isothermal/reference-density.
! This restriction avoids pretending a fixed thermal mask moves with the rotor.
module lica_lowmach_state
 use iso_c_binding
 use ieee_arithmetic,only:ieee_is_finite
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,M1,M2,M3,X,Y,Z,REI,DT,DTT,DTCONST,DTCONSTI,TEST1,RESID1,TIME,NTIME,NFC_INTP,NFC_INNER,VVDX,VVDY,VVDZ
 use mod_flowarray,only:U,V,W,P,TNU,QMASS,RHS1,INOUT,IFC,JFC,KFC,MPI,GFI,FCVAVG
 use mod_rotor_motion,only:physical_diameter,reference_time,reference_speed,axis_x_mm
 use mod_ibm_pressure_neumann,only:pressure_gradient,prepare_pressure_neumann,center_phi,node_velocity,previous_fluid
 use mod_ibm_surface_velocity,only:surface_velocity,extension_velocity
 use pressure_projection,only:project_grid
 implicit none
 real(c_double),parameter::lm_reference_density=1d0
 real(c_double)::density_reference_si,trial_dt,last_residual(10)
 real(c_double),allocatable::lm_rho(:,:,:),begin_rho(:,:,:),lm_rx(:,:,:),lm_ry(:,:,:),lm_rz(:,:,:)
 real(c_double),allocatable::pu(:,:,:),pv(:,:,:),pw(:,:,:),pp(:,:,:),pq(:,:,:),prx(:,:,:),pry(:,:,:),prz(:,:,:)
 real(c_double),allocatable::trial_rhs(:,:,:),trial_pressure(:,:,:)
 real(c_double),allocatable::free_u(:,:,:),free_v(:,:,:),free_w(:,:,:),pressure_guess(:,:,:),left_pb(:,:),right_pb(:,:)
 real(c_double),allocatable::iterate_u(:,:,:),iterate_v(:,:,:),iterate_w(:,:,:)
 real(c_double),allocatable::base_pressure(:,:,:),old_pressure_gradient(:,:,:,:)
 integer(c_int),allocatable::thermal_allowed(:,:,:)
 logical::density_configured=.false.,density_pending=.false.,have_iterate=.false.,have_pressure_base=.false.
contains
 subroutine fan_density_initialize(rho)
  real(c_double),intent(in)::rho
  integer::unit,dims(3)
  real(c_double)::saved_time,saved_reference
  character(24)::mode
  character(8)::magic
  logical::exists
  allocate(lm_rho(N1M,N2M,N3M),begin_rho(N1M,N2M,N3M),thermal_allowed(N1M,N2M,N3M))
  allocate(lm_rx(N1,N2M,N3M),lm_ry(N1M,N2,N3M),lm_rz(N1M,N2M,N3))
  allocate(pu(0:M1,0:M2,0:M3),pv(0:M1,0:M2,0:M3),pw(0:M1,0:M2,0:M3),pp(0:M1,0:M2,0:M3),pq(N1M,N2M,N3M))
  allocate(trial_rhs(0:M1,0:M2,0:M3),trial_pressure(0:M1,0:M2,0:M3))
  allocate(free_u(0:M1,0:M2,0:M3),free_v(0:M1,0:M2,0:M3),free_w(0:M1,0:M2,0:M3),pressure_guess(0:M1,0:M2,0:M3))
  allocate(left_pb(N2M,N3M),right_pb(N2M,N3M))
  allocate(iterate_u(0:M1,0:M2,0:M3),iterate_v(0:M1,0:M2,0:M3),iterate_w(0:M1,0:M2,0:M3))
  allocate(base_pressure(0:M1,0:M2,0:M3),old_pressure_gradient(N1M,N2M,N3M,3))
  allocate(prx(N1,N2M,N3M),pry(N1M,N2,N3M),prz(N1M,N2M,N3))
  density_reference_si=rho;lm_rho=1;thermal_allowed=0;last_residual=0
  open(newunit=unit,file='density_initialization.in',status='old');read(unit,*)mode;close(unit)
  if(mode=='restart')then
   open(newunit=unit,file='fan_density_restart.bin',access='stream',form='unformatted',status='old')
   read(unit)magic,dims,saved_time,saved_reference,lm_rho;close(unit)
   if(magic/='FANDEN01'.or.any(dims/=[N1M,N2M,N3M]).or.abs(saved_reference/rho-1d0)>1d-12)error stop 'Density restart identity differs'
   if(abs(saved_time-TIME*reference_time)>1d-12)error stop 'Density and rotor restart times differ'
   call fan_density_restore_runtime()
  elseif(mode/='constant_reference')then
   error stop 'Explicit reference-density initialization or matching density restart required'
  endif
  if(any(lm_rho<=0).or..not.all(ieee_is_finite(lm_rho)))error stop 'Invalid native initial density'
  call fan_density_refresh()
 end subroutine

 subroutine fan_density_save_runtime()
  integer::unit
  integer(c_int)::fluid_history(N1M,N2M,N3M)
  if(density_pending)error stop 'Cannot save runtime inside an unaccepted physical step'
  fluid_history=merge(1_c_int,0_c_int,previous_fluid)
  open(newunit=unit,file='fan_coupling_runtime.bin',access='stream',form='unformatted',status='replace')
  write(unit)'FANRT001',[N1M,N2M,N3M],TIME*reference_time,DT,DTT,NTIME,fluid_history
  close(unit)
 end subroutine

 subroutine fan_density_restore_runtime()
  integer::unit,dims(3),saved_step
  integer(c_int)::fluid_history(N1M,N2M,N3M)
  real(c_double)::saved_time,saved_dt,saved_dtt
  character(8)::magic
  open(newunit=unit,file='fan_coupling_runtime.bin',access='stream',form='unformatted',status='old')
  read(unit)magic,dims,saved_time,saved_dt,saved_dtt,saved_step,fluid_history
  close(unit)
  if(magic/='FANRT001'.or.any(dims/=[N1M,N2M,N3M]))error stop 'Runtime restart shape/version differs'
  if(abs(saved_time-TIME*reference_time)>1d-12.or.abs(saved_dt-DT)>1d-12)error stop 'Runtime and flow restart time differ'
  if(.not.ieee_is_finite(saved_dtt).or.saved_dtt<=0.or.saved_step<0.or.any(fluid_history<0).or.any(fluid_history>1)) &
   error stop 'Invalid runtime restart state'
  DTT=saved_dtt;NTIME=saved_step;previous_fluid=fluid_history==1
 end subroutine

 subroutine fan_density_configure(allowed,info) bind(C)
  integer(c_int),intent(in)::allowed(N1M,N2M,N3M)
  integer(c_int),intent(out)::info
  integer::i
  info=0
  if(any(allowed<0).or.any(allowed>1))then
   info=-1;return
  endif
  do i=1,N1M
   if(X(i)*physical_diameter+axis_x_mm/1000d0<-.058d0.and.any(allowed(i,:,:)==1))then
    info=-2;return
   endif
  enddo
  if(any(abs(lm_rho-1d0)>1d-13.and.allowed==0))then
   info=-3;return
  endif
  thermal_allowed=allowed;density_configured=.true.
 end subroutine

 real(c_double) function rho_cell(i,j,k)result(r)
  integer,intent(in)::i,j,k
  r=lm_rho(max(1,min(N1M,i)),max(1,min(N2M,j)),max(1,min(N3M,k)))
 end function

 subroutine fan_density_refresh()
  integer::i,j,k
  do k=1,N3M
   do j=1,N2M
    do i=1,N1
     lm_rx(i,j,k)=.5d0*(rho_cell(i-1,j,k)+rho_cell(i,j,k))
     if((i==1.and.U(i,j,k)>0).or.(i==N1.and.U(i,j,k)<0))lm_rx(i,j,k)=1
    enddo
   enddo
   do j=1,N2
    do i=1,N1M
     lm_ry(i,j,k)=.5d0*(rho_cell(i,j-1,k)+rho_cell(i,j,k))
    enddo
   enddo
  enddo
  do k=1,N3
   do j=1,N2M
    do i=1,N1M
     lm_rz(i,j,k)=.5d0*(rho_cell(i,j,k-1)+rho_cell(i,j,k))
    enddo
   enddo
  enddo
 end subroutine

 real(c_double) function lm_face(c,i,j,k)result(r)
  integer,intent(in)::c,i,j,k
  select case(c)
  case(1);r=lm_rx(max(1,min(N1,i)),max(1,min(N2M,j)),max(1,min(N3M,k)))
  case(2);r=lm_ry(max(1,min(N1M,i)),max(1,min(N2,j)),max(1,min(N3M,k)))
  case(3);r=lm_rz(max(1,min(N1M,i)),max(1,min(N2M,j)),max(1,min(N3,k)))
  end select
 end function

 real(c_double) function lm_phi(i,j,k)result(value)
  integer,intent(in)::i,j,k
  integer::ii,jj,kk
  ii=max(1,min(N1M,i));jj=max(1,min(N2M,j));kk=max(1,min(N3M,k))
  value=(REI/3d0-2d0*TNU(ii,jj,kk)/3d0)*((U(ii+1,jj,kk)-U(ii,jj,kk))/(X(ii+1)-X(ii)) &
    +(V(ii,jj+1,kk)-V(ii,jj,kk))/(Y(jj+1)-Y(jj))+(W(ii,jj,kk+1)-W(ii,jj,kk))/(Z(kk+1)-Z(kk)))
 end function

 real(c_double) function lm_dilation(c,i,j,k)result(value)
  integer,intent(in)::c,i,j,k
  value=0
  select case(c)
  case(1);if(i>1)value=(lm_phi(i,j,k)-lm_phi(i-1,j,k))/(.5d0*(X(i+1)-X(i-1)))
  case(2);if(j>1)value=(lm_phi(i,j,k)-lm_phi(i,j-1,k))/(.5d0*(Y(j+1)-Y(j-1)))
  case(3);if(k>1)value=(lm_phi(i,j,k)-lm_phi(i,j,k-1))/(.5d0*(Z(k+1)-Z(k-1)))
  end select
 end function

 subroutine fan_density_begin()
  if(.not.density_configured.or.density_pending)error stop 'Configure and commit density before next physical step'
  begin_rho=lm_rho
  left_pb=-.5d0*max(U(1,1:N2M,1:N3M),0d0)**2
  right_pb=-.5d0*min(U(N1,1:N2M,1:N3M),0d0)**2
 end subroutine

 subroutine fan_density_save_free()
  ! Save the pressure-free, unforced momentum predictor ONCE. Later Picard
  ! iterations rebuild only pressure and the simultaneous IBM constraints;
  ! they must not re-advance convection/diffusion or the rotor clock.
  free_u=U;free_v=V;free_w=W
  free_u(2:N1M,1:N2M,1:N3M)=free_u(2:N1M,1:N2M,1:N3M)+RHS1(2:N1M,1:N2M,1:N3M,1)
  free_v(1:N1M,2:N2M,1:N3M)=free_v(1:N1M,2:N2M,1:N3M)+RHS1(1:N1M,2:N2M,1:N3M,2)
  free_w(1:N1M,1:N2M,2:N3M)=free_w(1:N1M,1:N2M,2:N3M)+RHS1(1:N1M,1:N2M,2:N3M,3)
  free_u(1,1:N2M,1:N3M)=free_u(2,1:N2M,1:N3M)*lm_rx(2,:,:)/lm_rx(1,:,:)
  free_u(N1,1:N2M,1:N3M)=free_u(N1M,1:N2M,1:N3M)*lm_rx(N1M,:,:)/lm_rx(N1,:,:)
  if(.not.all(ieee_is_finite(free_u(1:N1,1:N2M,1:N3M))).or. &
     .not.all(ieee_is_finite(free_v(1:N1M,1:N2,1:N3M))).or. &
     .not.all(ieee_is_finite(free_w(1:N1M,1:N2M,1:N3))))error stop 'Nonfinite physical free momentum predictor'
 end subroutine

 subroutine fan_density_save_predictor()
  pu=U;pv=V;pw=W;pp=P;pressure_guess=P;pq=QMASS;prx=lm_rx;pry=lm_ry;prz=lm_rz;trial_dt=DT;density_pending=.true.
  have_iterate=.false.;have_pressure_base=.false.
 end subroutine

 subroutine fan_density_trial(target_si,diagnostics,info) bind(C)
  real(c_double),intent(in)::target_si(N1M,N2M,N3M)
  real(c_double),intent(out)::diagnostics(10)
  integer(c_int),intent(out)::info
  real(c_double)::target(N1M,N2M,N3M),residual,net,scale,h(3)
  real(c_double),allocatable::mx(:,:,:),my(:,:,:),mz(:,:,:),correction(:),boundary(:),mass_rate(:)
  real(c_double)::linear,before,after,net_before,net_after
  integer(c_int)::iterations,projection_info
  integer::i,j,k
  info=0;diagnostics=0;target=target_si/density_reference_si
  if(.not.density_pending.or..not.all(ieee_is_finite(target)).or.any(target<=0))then
   info=-1;return
  endif
  if(any(abs(target-1d0)>1d-13.and.thermal_allowed==0))then
   info=-2;return
  endif
  U=pu;V=pv;W=pw;P=pressure_guess;lm_rho=target;call fan_density_refresh()
  DTCONST=trial_dt;DTCONSTI=1d0/trial_dt;TEST1=1d-9/trial_dt;trial_rhs=0;trial_pressure=0
  call AMBIENT_GHOSTS()
  P(0,1:N2M,1:N3M)=2d0*left_pb-P(1,1:N2M,1:N3M)
  P(N1,1:N2M,1:N3M)=2d0*right_pb-P(N1M,1:N2M,1:N3M)
  if(.not.have_pressure_base)then
   ! The original reconstruction is an OLD physical-pressure predictor,
   ! applied once for the new geometry. The incremental pressure gradient
   ! must remain the central gradient paired with the projection divergence.
   ! Reconstructing every pressure correction changes that operator.
   call prepare_pressure_neumann()
   old_pressure_gradient=pressure_gradient;base_pressure=P;pressure_guess=P
   have_pressure_base=.true.
  else
   trial_pressure=P-base_pressure
   pressure_gradient=old_pressure_gradient
   do k=1,N3M
    do j=1,N2M
     do i=1,N1M
      pressure_gradient(i,j,k,1)=pressure_gradient(i,j,k,1)+(trial_pressure(i,j,k)-trial_pressure(i-1,j,k))*VVDX(i)
      pressure_gradient(i,j,k,2)=pressure_gradient(i,j,k,2)+(trial_pressure(i,j,k)-trial_pressure(i,j-1,k))*VVDY(j)
      pressure_gradient(i,j,k,3)=pressure_gradient(i,j,k,3)+(trial_pressure(i,j,k)-trial_pressure(i,j,k-1))*VVDZ(k)
     enddo
    enddo
   enddo
  endif
  U=free_u;V=free_v;W=free_w
  U(1:N1,1:N2M,1:N3M)=free_u(1:N1,1:N2M,1:N3M)*prx/lm_rx
  V(1:N1M,1:N2,1:N3M)=free_v(1:N1M,1:N2,1:N3M)*pry/lm_ry
  W(1:N1M,1:N2M,1:N3)=free_w(1:N1M,1:N2M,1:N3)*prz/lm_rz
  U(2:N1M,1:N2M,1:N3M)=U(2:N1M,1:N2M,1:N3M)-trial_dt*pressure_gradient(2:N1M,1:N2M,1:N3M,1)/lm_rx(2:N1M,:,:)
  V(1:N1M,2:N2M,1:N3M)=V(1:N1M,2:N2M,1:N3M)-trial_dt*pressure_gradient(1:N1M,2:N2M,1:N3M,2)/lm_ry(:,2:N2M,:)
  W(1:N1M,1:N2M,2:N3M)=W(1:N1M,1:N2M,2:N3M)-trial_dt*pressure_gradient(1:N1M,1:N2M,2:N3M,3)/lm_rz(:,:,2:N3M)
  U(1,1:N2M,1:N3M)=U(1,1:N2M,1:N3M)-trial_dt*(P(1,1:N2M,1:N3M)-P(0,1:N2M,1:N3M))/(X(2)-X(1))/lm_rx(1,:,:)
  U(N1,1:N2M,1:N3M)=U(N1,1:N2M,1:N3M)-trial_dt*(P(N1,1:N2M,1:N3M)-P(N1M,1:N2M,1:N3M))/(X(N1)-X(N1M))/lm_rx(N1,:,:)
  ! One first-order physical stage: Picard iterations are not additional
  ! stages and must not accumulate force averages across nonlinear trials.
  RHS1=0;FCVAVG=0;call RHS_IBM()
  U(2:N1M,1:N2M,1:N3M)=U(2:N1M,1:N2M,1:N3M)+RHS1(2:N1M,1:N2M,1:N3M,1)
  V(1:N1M,2:N2M,1:N3M)=V(1:N1M,2:N2M,1:N3M)+RHS1(1:N1M,2:N2M,1:N3M,2)
  W(1:N1M,1:N2M,2:N3M)=W(1:N1M,1:N2M,2:N3M)+RHS1(1:N1M,1:N2M,2:N3M,3)
  call DIVGS(trial_rhs);pq=QMASS
  trial_rhs(1:N1M,1:N2M,1:N3M)=trial_rhs(1:N1M,1:N2M,1:N3M)+(lm_rho-begin_rho)/trial_dt**2
  allocate(mx(N1,N2M,N3M),my(N1M,N2,N3M),mz(N1M,N2M,N3),correction(N1M*N2M*N3M), &
    mass_rate(N1M*N2M*N3M),boundary(2*(N2M*N3M+N1M*N3M+N1M*N2M)))
  mx=lm_rx*U(1:N1,1:N2M,1:N3M);my=lm_ry*V(1:N1M,1:N2,1:N3M);mz=lm_rz*W(1:N1M,1:N2M,1:N3)
  mass_rate=reshape((lm_rho-begin_rho)/trial_dt-pq,[N1M*N2M*N3M]);boundary=0
  call project_grid(int(N1M,c_int),int(N2M,c_int),int(N3M,c_int),X(1:N1),Y(1:N2),Z(1:N3), &
    [0_c_int,0_c_int,0_c_int],[1_c_int,1_c_int,0_c_int,0_c_int,0_c_int,0_c_int],boundary,trial_dt,1d0, &
    mx,my,mz,correction,1d-10,20000_c_int,linear,before,after,net_before,net_after,iterations,projection_info,mass_rate=mass_rate)
  if(projection_info/=0)then
   write(*,*)'Native density projection failed',projection_info,linear,iterations
   info=-4;return
  endif
  trial_pressure(1:N1M,1:N2M,1:N3M)=reshape(correction,[N1M,N2M,N3M])
  U(1:N1,1:N2M,1:N3M)=mx/lm_rx;V(1:N1M,1:N2,1:N3M)=my/lm_ry;W(1:N1M,1:N2M,1:N3)=mz/lm_rz
  P(1:N1M,1:N2M,1:N3M)=pressure_guess(1:N1M,1:N2M,1:N3M)+trial_pressure(1:N1M,1:N2M,1:N3M)
  pressure_guess(1:N1M,1:N2M,1:N3M)=pressure_guess(1:N1M,1:N2M,1:N3M)+.7d0*trial_pressure(1:N1M,1:N2M,1:N3M)
  call AMBIENT_GHOSTS()
  diagnostics=0
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     residual=mass_divergence(i,j,k)-pq(i,j,k)+(lm_rho(i,j,k)-begin_rho(i,j,k))/trial_dt
     h=[X(i+1)-X(i),Y(j+1)-Y(j),Z(k+1)-Z(k)]
     diagnostics(1)=max(diagnostics(1),abs(residual));diagnostics(2)=diagnostics(2)+residual*product(h)
     diagnostics(3)=diagnostics(3)+pq(i,j,k)*product(h)
     diagnostics(4)=diagnostics(4)+(lm_rho(i,j,k)-begin_rho(i,j,k))*product(h)/trial_dt
    enddo
   enddo
  enddo
  diagnostics(1)=diagnostics(1)*density_reference_si/reference_time
  diagnostics(2:4)=diagnostics(2:4)*density_reference_si*physical_diameter**3/reference_time
  diagnostics(5)=maxval(abs(trial_pressure(1:N1M,1:N2M,1:N3M)))*density_reference_si*reference_speed**2
  diagnostics(6)=maxval(abs(trial_pressure(1:N1M,1:N2M,1:N3M)),mask=center_phi>1d-10)*density_reference_si*reference_speed**2
  diagnostics(7)=maxval(abs(trial_pressure(1:N1M,1:N2M,1:N3M)),mask=center_phi<=1d-10)*density_reference_si*reference_speed**2
  diagnostics(8)=1d99
  if(have_iterate)then
   diagnostics(8)=max( &
    maxval(abs(U(1:N1M,1:N2M,1:N3M)-iterate_u(1:N1M,1:N2M,1:N3M)),mask=INOUT(1:N1M,1:N2M,1:N3M,1)==1), &
    maxval(abs(V(1:N1M,1:N2M,1:N3M)-iterate_v(1:N1M,1:N2M,1:N3M)),mask=INOUT(1:N1M,1:N2M,1:N3M,2)==1), &
    maxval(abs(W(1:N1M,1:N2M,1:N3M)-iterate_w(1:N1M,1:N2M,1:N3M)),mask=INOUT(1:N1M,1:N2M,1:N3M,3)==1), &
    maxval(abs(U(N1,1:N2M,1:N3M)-iterate_u(N1,1:N2M,1:N3M))))*reference_speed
  endif
  iterate_u=U;iterate_v=V;iterate_w=W;have_iterate=.true.
  call audit_current_constraints(diagnostics(9),diagnostics(10))
  last_residual=diagnostics
  if(.not.all(ieee_is_finite(U)).or..not.all(ieee_is_finite(P)))info=-3
 end subroutine

 subroutine audit_current_constraints(interpolation,inner)
  ! Independently evaluate the actual linear interpolation equations using
  ! the post-projection velocity, without rerunning or altering IBM forcing.
  real(c_double),intent(out)::interpolation,inner
  real(c_double)::target,g
  integer::l,n,a,b,c,ix(0:2),jy(0:2),kz(0:2),i,j,k
  interpolation=0;inner=0
  do l=1,3
   do n=1,NFC_INTP(l)
    do a=0,2
     ix(a)=IFC(n,l)+a*MPI(n,l,1);jy(a)=JFC(n,l)+a*MPI(n,l,2);kz(a)=KFC(n,l)+a*MPI(n,l,3)
    enddo
    if(ix(2)>=N1.or.ix(2)<=0)call reindex_i(ix(1),ix(2))
    if(kz(2)>=N3.or.kz(2)<=0)call reindex_k(kz(1),kz(2))
    target=GFI(n,l,0,0,0)*surface_velocity(n,l)
    do c=0,2
     do b=0,2
      do a=0,2
       if(a+b+c==0)cycle
       g=GFI(n,l,a,b,c)
       if(g==0)cycle
       target=target+g*node_velocity(ix(a),jy(b),kz(c),l)
      enddo
     enddo
    enddo
    interpolation=max(interpolation,abs(node_velocity(IFC(n,l),JFC(n,l),KFC(n,l),l)-target))
   enddo
   do n=NFC_INTP(l)+1,NFC_INTP(l)+NFC_INNER(l)
    inner=max(inner,abs(node_velocity(IFC(n,l),JFC(n,l),KFC(n,l),l)-extension_velocity(n,l)))
   enddo
  enddo
  interpolation=interpolation*reference_speed;inner=inner*reference_speed
 end subroutine

 real(c_double) function mass_divergence(i,j,k)result(value)
  integer,intent(in)::i,j,k
  value=(lm_rx(i+1,j,k)*U(i+1,j,k)-lm_rx(i,j,k)*U(i,j,k))/(X(i+1)-X(i)) &
       +(lm_ry(i,j+1,k)*V(i,j+1,k)-lm_ry(i,j,k)*V(i,j,k))/(Y(j+1)-Y(j)) &
       +(lm_rz(i,j,k+1)*W(i,j,k+1)-lm_rz(i,j,k)*W(i,j,k))/(Z(k+1)-Z(k))
 end function

 subroutine fan_density_mass_fields(mx,my,mz,cell_density) bind(C)
  real(c_double),intent(out)::mx(N1,N2M,N3M),my(N1M,N2,N3M),mz(N1M,N2M,N3),cell_density(N1M,N2M,N3M)
  mx=lm_rx*U(1:N1,1:N2M,1:N3M)*density_reference_si*reference_speed
  my=lm_ry*V(1:N1M,1:N2,1:N3M)*density_reference_si*reference_speed
  mz=lm_rz*W(1:N1M,1:N2M,1:N3)*density_reference_si*reference_speed
  cell_density=lm_rho*density_reference_si
 end subroutine

 subroutine fan_density_pressure_iterate(state_pa,residual_pa,info) bind(C)
  real(c_double),intent(out)::state_pa(N1M,N2M,N3M),residual_pa(N1M,N2M,N3M)
  integer(c_int),intent(out)::info
  real(c_double)::scale
  info=0
  if(.not.density_pending.or..not.have_iterate)then
   info=-1;return
  endif
  scale=density_reference_si*reference_speed**2
  ! Recover the exact pre-update state whose fixed-point residual was just
  ! evaluated. An optional accelerator replaces ONLY the next iterate.
  residual_pa=trial_pressure(1:N1M,1:N2M,1:N3M)*scale
  state_pa=pressure_guess(1:N1M,1:N2M,1:N3M)*scale-.7d0*residual_pa
 end subroutine

 subroutine fan_density_set_pressure_iterate(state_pa,info) bind(C)
  real(c_double),intent(in)::state_pa(N1M,N2M,N3M)
  integer(c_int),intent(out)::info
  info=0
  if(.not.density_pending.or..not.have_iterate.or..not.all(ieee_is_finite(state_pa)))then
   info=-1;return
  endif
  pressure_guess(1:N1M,1:N2M,1:N3M)=state_pa/(density_reference_si*reference_speed**2)
 end subroutine

 subroutine fan_density_accept()
  integer::unit
  if(.not.density_pending)error stop 'No pending native density step'
  if(maxval(abs(lm_rho-begin_rho))>0.and.last_residual(1)>1d-5)error stop 'Native physical mass defect exceeds 1e-5 kg/m3/s'
  density_pending=.false.
  open(newunit=unit,file='fan_density_restart.bin',access='stream',form='unformatted',status='replace')
  write(unit)'FANDEN01',[N1M,N2M,N3M],TIME*reference_time,density_reference_si,lm_rho;close(unit)
 end subroutine
end module
