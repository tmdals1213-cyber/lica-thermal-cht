! Original LICA momentum/ADI callable predictor for stationary surface IBM.
! Surface constraints and conservative partial-face pressure projection are
! applied by the host after EACH native RK stage, not once after a full step.
module gyroid_native_api
 use iso_c_binding
 use omp_lib,only:omp_set_num_threads,omp_set_dynamic,omp_get_max_threads,omp_get_num_threads
 use mod_common
 use mod_flowarray
 use mod_ibm_pressure_neumann,only:pressure_gradient
 implicit none
 real(c_double),parameter::length_ref=.02d0,time_ref=.1d0,speed_ref=.2d0
 logical::ready=.false.
contains
 subroutine gyroid_configure_threads(nthreads) bind(C)
  integer(c_int),value::nthreads
  logical(kind=4)::dynamic
  if(nthreads<1)error stop 'Positive native thread count required'
  dynamic=.false.;call omp_set_dynamic(dynamic);call omp_set_num_threads(nthreads)
 end subroutine
 subroutine gyroid_parallel_info(max_threads,team_threads) bind(C)
  integer(c_int),intent(out)::max_threads,team_threads
  max_threads=omp_get_max_threads();team_threads=0
!$omp parallel shared(team_threads)
!$omp single
  team_threads=omp_get_num_threads()
!$omp end single
!$omp end parallel
 end subroutine
 subroutine gyroid_initialize(nu_si) bind(C)
  real(c_double),value::nu_si
  if(ready)error stop 'Native initialization only once per worker'
  RE=length_ref*speed_ref/nu_si;REI=1d0/RE
  IPX=0;IPZ=1;ICH=0;IDPDX=0;PMI=0;PHCAP=0
  JUT=0;JUB=0;JWT=0;JWB=0;JVT=0;KUT=0;KUB=0;KVT=0;KVB=0
  IBMON=0;MASSON=0;IMOVINGON=0;ILES=0;IAVG=0;IREAD=0;NTEST=0
  gridfile='grid.dat';call GEOM;call ALLO_ARRAY
  allocate(pressure_gradient(N1M,N2M,N3M,3));pressure_gradient=0
  DT=.001d0/time_ref;call RK3COEF;call LHSINIT
  ready=.true.;call gyroid_reset()
 end subroutine

 subroutine gyroid_reset() bind(C)
  U=0;V=0;W=0;P=0;RHS1=0;TNU=0;TNUX=0;TNUY=0;TNUZ=0
  RK3XO=0;RK3YO=0;RK3ZO=0;RK3XOO=0;RK3YOO=0;RK3ZOO=0
  TIME=0;NTIME=0;pressure_gradient=0
 end subroutine

 subroutine gyroid_stage(dt_si,stage,ux,uy,uz,stage_dt) bind(C)
  real(c_double),value::dt_si
  integer(c_int),value::stage
  real(c_double),intent(inout)::ux(N1,N2M,N3M),uy(N1M,N2,N3M),uz(N1M,N2M,N3)
  real(c_double),intent(out)::stage_dt
  if(.not.ready.or.stage<1.or.stage>3.or.dt_si<=0)error stop 'Invalid native stage'
  U(1:N1,1:N2M,1:N3M)=ux/speed_ref
  V(1:N1M,1:N2,1:N3M)=uy/speed_ref
  W(1:N1M,1:N2M,1:N3)=uz/speed_ref
  call gyroid_boundaries(.false.)
  DT=dt_si/time_ref;MSUB=int(stage)
  if(stage==1)NTIME=NTIME+1
  ALPHA=.5d0*(GAMMA(MSUB)+RO(MSUB));DTCONST=DT*(GAMMA(MSUB)+RO(MSUB));DTCONSTI=1d0/DTCONST
  ACOEF=ALPHA*DT/RE;ACOEFI=1d0/ACOEF
  pressure_gradient=0 ! Total pressure comes from this stage's joint projection.
  call RHSNLHS
  ux=U(1:N1,1:N2M,1:N3M)*speed_ref
  uy=V(1:N1M,1:N2,1:N3M)*speed_ref
  uz=W(1:N1M,1:N2M,1:N3)*speed_ref
  stage_dt=DTCONST*time_ref
  if(stage==3)TIME=TIME+DT
 end subroutine

 subroutine gyroid_boundaries(predictor)
  logical,intent(in)::predictor
  ! The inlet vector is supplied by the host's surface-aware prescribed map.
  if(predictor)then
   U(N1,:,:)=U(N1M,:,:)
   U(1,:,:)=U(2,:,:)
  endif
  V(0,:,:)=0;W(0,:,:)=0
  V(N1,:,:)=V(N1M,:,:);W(N1,:,:)=W(N1M,:,:)
  U(:,0,:)=0;U(:,N2,:)=0;V(:,1,:)=0;V(:,N2,:)=0;W(:,0,:)=0;W(:,N2,:)=0
  U(:,:,0)=U(:,:,N3M);U(:,:,N3)=U(:,:,1)
  V(:,:,0)=V(:,:,N3M);V(:,:,N3)=V(:,:,1);W(:,:,0)=W(:,:,N3M);W(:,:,N3)=W(:,:,1)
 end subroutine
end module

subroutine CONVBC
 use mod_common
 DUOUT=0;DVOUT=0;DWOUT=0;DVTOP=0
end subroutine
subroutine AMBIENT_PREDICT
 use gyroid_native_api,only:gyroid_boundaries
 call gyroid_boundaries(.true.)
end subroutine
subroutine AMBIENT_PROJECT(phi)
 use mod_common,only:M1,M2,M3
 real*8,intent(in)::phi(0:M1,0:M2,0:M3)
 error stop 'Host surface projection must be used'
end subroutine
subroutine RHS_IBM
 error stop 'Rotor-specific forcing is replaced by host surface-intercept constraints'
end subroutine
subroutine RHSSGS
 error stop 'This first surface-IBM commissioning case is explicitly laminar'
end subroutine
subroutine real_time(t)
 real*8,intent(out)::t
 call cpu_time(t)
end subroutine
