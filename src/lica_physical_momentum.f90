! Physical-time conservative momentum predictor using the original LICA RHS.
! Explicit first-order convection/stress; NO steady ADI/pseudo-time iteration.
! Pressure is applied once, by the separate physical mass projection.
! Current bridge: stationary whole-cell walls, prescribed x inlet, periodic z.
module lica_physical_momentum
 use iso_c_binding
 use mod_common
 use mod_flowarray
 use mod_ibm_pressure_neumann,only:pressure_gradient
 use lica_solid_geometry,only:solid_initialize,solid_enforce,solid_rhs_zero
 use lica_lowmach_state,only:lm_initialize,lm_rho,lm_nu,lm_rx,lm_ry,lm_rz,lm_face,lm_mu
 use lica_open_channel,only:open_initialize,open_boundaries,speed_scale,t_scale
 implicit none
 logical::initialized=.false.
contains
 subroutine native_physical_initialize(nu,rho) bind(C)
  real(c_double),value::nu,rho
  if(initialized)error stop 'One native physical context per process'
  RE=.02d0*.2d0/nu;REI=1d0/RE;IPX=0;IPZ=1;ICH=0;IDPDX=0;PMI=0;PHCAP=0
  JUT=0;JUB=0;JWT=0;JWB=0;JVT=0;KUT=0;KUB=0;KVT=0;KVB=0
  IBMON=0;MASSON=0;IMOVINGON=0;ILES=0;IAVG=0;IREAD=0;NTEST=0
  gridfile='grid.dat';call GEOM;call ALLO_ARRAY
  U=0;V=0;W=0;P=0;RHS1=0;TNU=0;TNUX=0;TNUY=0;TNUZ=0
  RK3XO=0;RK3YO=0;RK3ZO=0;RK3XOO=0;RK3YOO=0;RK3ZOO=0
  allocate(pressure_gradient(N1M,N2M,N3M,3));pressure_gradient=0
  call solid_initialize(.02d0,nu);call lm_initialize(nu,rho)
  call open_initialize(.02d0,.1d0,rho)
  TIME=0;NTIME=0;MSUB=1;GAMMA=0;RO=0;GAMMA(1)=1;ALPHA=.5d0
  initialized=.true.
 end subroutine

 subroutine native_physical_predict(dt_si,density,ux,uy,uz,mx,my,mz) bind(C)
  real(c_double),value::dt_si
  real(c_double),intent(in)::density(N1M*N2M*N3M)
  real(c_double),intent(in)::ux(N1,N2M,N3M),uy(N1M,N2,N3M),uz(N1M,N2M,N3)
  real(c_double),intent(out)::mx(N1,N2M,N3M),my(N1M,N2,N3M),mz(N1M,N2M,N3)
  integer::i,j,k
  if(.not.initialized.or.dt_si<=0)error stop 'Initialize physical predictor and supply positive physical dt'
  lm_rho=density;lm_nu=lm_mu/lm_rho
  do k=1,N3M
   do j=1,N2M
    do i=1,N1
     lm_rx(i,j,k)=lm_face(1,i,j,k)
    enddo
   enddo
   do j=1,N2
    do i=1,N1M
     lm_ry(i,j,k)=lm_face(2,i,j,k)
    enddo
   enddo
  enddo
  do k=1,N3
   do j=1,N2M
    do i=1,N1M
     lm_rz(i,j,k)=lm_face(3,i,j,k)
    enddo
   enddo
  enddo
  U(1:N1,1:N2M,1:N3M)=ux/speed_scale
  V(1:N1M,1:N2,1:N3M)=uy/speed_scale
  W(1:N1M,1:N2M,1:N3)=uz/speed_scale
  call open_boundaries(.false.)
  DT=dt_si/t_scale;DTCONST=DT;DTCONSTI=1d0/DT
  pressure_gradient=0;RHS1=0
  call RHS
  call solid_rhs_zero()
  ! The patched RHS is (-div(m*u)+div(tau))/rho_face in velocity units.
  ! Store rho*u, never (u_new-u_old) at a frozen new density.
  U(2:N1M,1:N2M,1:N3M)=U(2:N1M,1:N2M,1:N3M)+RHS1(2:N1M,1:N2M,1:N3M,1)
  V(1:N1M,2:N2M,1:N3M)=V(1:N1M,2:N2M,1:N3M)+RHS1(1:N1M,2:N2M,1:N3M,2)
  W(1:N1M,1:N2M,1:N3M)=W(1:N1M,1:N2M,1:N3M)+RHS1(1:N1M,1:N2M,1:N3M,3)
  call open_boundaries(.true.)
  mx=lm_rx*U(1:N1,1:N2M,1:N3M)*speed_scale
  my=lm_ry*V(1:N1M,1:N2,1:N3M)*speed_scale
  mz=lm_rz*W(1:N1M,1:N2M,1:N3)*speed_scale
 end subroutine
end module
