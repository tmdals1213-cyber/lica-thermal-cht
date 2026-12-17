! Native open-channel boundary and incremental pressure bridge.
! Original LICA momentum operators remain unmodified; no IBM geometry is used.
! p_si is the caller's momentum pressure: static for laminar flow, or modified
! p_static + 2*rho*k/3 for SST with the isotropic Reynolds stress absorbed once.
module lica_open_channel
 use iso_c_binding
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,X,Y,Z,IPX,IPZ,IBMON,DTCONST
 use mod_flowarray,only:U,V,W,P
 use mod_ibm_pressure_neumann,only:pressure_gradient
 use pressure_projection,only:project_velocity
 implicit none
 private
 public::open_initialize,open_boundaries,open_pressure_gradient,open_project
 public::p_si,inlet_u,l_scale,t_scale,speed_scale,density_si,max_divergence,relative_flux_defect
 real(c_double),allocatable::p_si(:,:,:),inlet_u(:),ex(:),ey(:),ez(:),vx(:,:,:),vy(:,:,:),vz(:,:,:),correction(:),boundary_pressure(:)
 real(c_double)::l_scale,t_scale,speed_scale,density_si,max_divergence,relative_flux_defect
 logical::refine_projection=.false.
 integer,public::projection_refinement_count=0
contains
 subroutine open_initialize(length,time,rho,refine)
  real(c_double),intent(in)::length,time,rho
  logical,intent(in),optional::refine
  integer::unit,j
  if(IPX/=0.or.IPZ/=1.or.IBMON/=0)error stop 'Open channel requires x openings, periodic z and no IBM'
  if(min(length,time,rho)<=0)error stop 'Invalid open-channel physical scales'
  refine_projection=.false.;projection_refinement_count=0
  if(present(refine))refine_projection=refine
  l_scale=length;t_scale=time;speed_scale=length/time;density_si=rho
  allocate(p_si(N1M,N2M,N3M),inlet_u(N2M),ex(N1),ey(N2),ez(N3))
  allocate(vx(N1,N2M,N3M),vy(N1M,N2,N3M),vz(N1M,N2M,N3),correction(N1M*N2M*N3M))
  allocate(boundary_pressure(2*(N2M*N3M+N1M*N3M+N1M*N2M)));boundary_pressure=0
  ex=X(1:N1)*length;ey=Y(1:N2)*length;ez=Z(1:N3)*length;p_si=0
  open(newunit=unit,file='inlet.dat',status='old')
  do j=1,N2M
   read(unit,*)inlet_u(j)
  enddo
  close(unit)
 end subroutine

 subroutine open_boundaries(predictor)
  logical,intent(in)::predictor
  integer::j,k
  ! Tangential boundary entries are located on the physical boundary, not
  ! mirrored ghost centres: the original VDX/VDY distances are half cells.
  do k=1,N3M
   do j=1,N2M
    U(1,j,k)=inlet_u(j)/speed_scale
   enddo
  enddo
  if(predictor)U(N1,:,:)=U(N1M,:,:)
  V(0,:,:)=0;W(0,:,:)=0
  V(N1,:,:)=V(N1M,:,:);W(N1,:,:)=W(N1M,:,:)
  U(:,0,:)=0;U(:,N2,:)=0;V(:,1,:)=0;V(:,N2,:)=0;W(:,0,:)=0;W(:,N2,:)=0
  U(:,:,0)=U(:,:,N3M);U(:,:,N3)=U(:,:,1)
  V(:,:,0)=V(:,:,N3M);V(:,:,N3)=V(:,:,1)
  W(:,:,0)=W(:,:,N3M);W(:,:,N3)=W(:,:,1)
 end subroutine

 subroutine open_pressure_gradient()
  integer::i,j,k,km
  real(c_double)::factor
  factor=t_scale**2/(density_si*l_scale);pressure_gradient=0
  do k=1,N3M
   km=modulo(k-2,int(N3M))+1
   do j=1,N2M
    do i=1,N1M
     if(i>1)pressure_gradient(i,j,k,1)=factor*(p_si(i,j,k)-p_si(i-1,j,k))/(.5d0*(ex(i+1)-ex(i-1)))
     if(j>1)pressure_gradient(i,j,k,2)=factor*(p_si(i,j,k)-p_si(i,j-1,k))/(.5d0*(ey(j+1)-ey(j-1)))
     pressure_gradient(i,j,k,3)=factor*(p_si(i,j,k)-p_si(i,j,km))/(.5d0*(ez(k+1)-ez(k)+ez(km+1)-ez(km)))
    enddo
   enddo
  enddo
 end subroutine

 subroutine open_project()
  integer(c_int)::info,iterations
  real(c_double)::relative,before,after,net_before,net_after,inlet_flux
  real(c_double)::total_correction(size(correction))
  integer::j,k,pass,passes,failure_unit
  vx=U(1:N1,1:N2M,1:N3M)*speed_scale
  vy=V(1:N1M,1:N2,1:N3M)*speed_scale
  vz=W(1:N1M,1:N2M,1:N3)*speed_scale
  total_correction=0;passes=1
  if(refine_projection)passes=3
  ! Defect correction uses the already corrected face velocity as a new RHS.
  ! Each extra pressure increment has homogeneous correction boundaries. This
  ! reduces pointwise divergence on stretched cells without relaxing acceptance
  ! or requiring a cancellation-dominated global solve below roundoff.
  do pass=1,passes
   call project_velocity(int(N1M,c_int),int(N2M,c_int),int(N3M,c_int),ex,ey,ez, &
      [0_c_int,0_c_int,1_c_int],[0_c_int,1_c_int,0_c_int,0_c_int,0_c_int,0_c_int],boundary_pressure, &
      DTCONST*t_scale,density_si,vx,vy,vz,correction,1d-11,20000_c_int,relative,before,after,net_before,net_after,iterations,info)
   if(info/=0)then
    ! Retain the actual failed provisional field for independent matrix replay.
    ! No velocity or pressure update is accepted after a failed linear solve.
    open(newunit=failure_unit,file='open_pressure_failure.bin',access='stream',form='unformatted',status='replace')
    write(failure_unit)'OPFAIL01',int([N1M,N2M,N3M,pass],c_int64_t),int([info,iterations],c_int64_t)
    write(failure_unit)DTCONST*t_scale,density_si,relative,ex,ey,ez,vx,vy,vz
    close(failure_unit)
    write(*,*)'Open pressure correction failed',info,relative,iterations
    error stop 'Open pressure correction rejected'
   endif
   total_correction=total_correction+correction
   if(pass>1)projection_refinement_count=projection_refinement_count+1
   if(after<=1d-9)exit
  enddo
  if(after>1d-7)then
   write(*,*)'Open projection divergence',before,after,net_before,net_after,relative,iterations
   error stop 'Open velocity violates mass conservation'
  endif
  U(1:N1,1:N2M,1:N3M)=vx/speed_scale
  V(1:N1M,1:N2,1:N3M)=vy/speed_scale
  W(1:N1M,1:N2M,1:N3)=vz/speed_scale
  p_si=p_si+reshape(total_correction,shape(p_si))
  P(1:N1M,1:N2M,1:N3M)=p_si/(density_si*speed_scale**2)
  inlet_flux=0
  do k=1,N3M
   do j=1,N2M
    inlet_flux=inlet_flux+vx(1,j,k)*(ey(j+1)-ey(j))*(ez(k+1)-ez(k))
   enddo
  enddo
  max_divergence=after;relative_flux_defect=abs(net_after)/max(abs(inlet_flux),1d-30)
  ! Preserve the corrected outlet normal face; only refresh other boundaries.
  call open_boundaries(.false.)
 end subroutine
end module
