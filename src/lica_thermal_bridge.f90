! Optional live adapter for the archived LICA 500 rpm source interface.
! This extension does not alter the momentum equations or original notices.
! Constant-property forced flow only; geometry must be stationary and matching.
module lica_thermal_bridge
 use iso_c_binding,only:c_int,c_double
 use iso_fortran_env,only:int64
 use thermal_core,only:thermal_be
 use mod_common,only:N1M,N2M,N3M,X,Y,Z,XMP,YMP,ZMP,TIME,NTIME,ILES
 use mod_flowarray,only:U,V,W
 use mod_rotor_motion,only:rotor_sdf,omega_now,reference_time,physical_diameter
 implicit none
 logical,save::enabled=.false.
 integer(c_int),save::dims(3),cells,nnz
 integer(c_int),allocatable,save::row(:),col(:),fluid(:)
 real(c_double),allocatable,save::g(:),cap(:),bc(:),source(:),temperature(:),rhocp(:),vol(:)
 real(c_double),allocatable,save::ex(:),ey(:),ez(:),adv(:),div(:),through(:),outgoing(:),old(:)
 real(c_double),save::length_scale,time_scale,inflow(6),thermal_time
 character(64),save::signature
contains
 subroutine lica_thermal_initialize()
  integer::unit,ios,i,j,k,n
  integer(c_int)::rdims(3)
  integer(int64)::step
  real(c_double)::rtime,phi
  character(8)::magic
  character(64)::rsignature
  logical::restart_exists
  inquire(file='thermal_model.bin',exist=enabled)
  if(.not.enabled)return
  if(ILES/=0)error stop 'Thermal v0.1 requires ILES=0: turbulent thermal diffusivity not implemented'
  open(newunit=unit,file='thermal_model.bin',access='stream',form='unformatted',status='old',convert='little_endian')
  read(unit)magic,signature,dims,nnz,length_scale,time_scale
  if(magic/='LICATH01')error stop 'Invalid thermal bundle'
  if(any(dims/=[int(N1M,c_int),int(N2M,c_int),int(N3M,c_int)]))error stop 'Thermal/LICA mesh dimensions differ'
  if(length_scale<=0.or.time_scale<=0)error stop 'Invalid thermal reference scales'
  if(abs(time_scale/reference_time-1d0)>1d-10.or.abs(length_scale/physical_diameter-1d0)>1d-10) &
   error stop 'Thermal/LICA physical reference scales differ'
  cells=product(dims)
  allocate(row(cells+1),col(nnz),g(nnz),cap(cells),bc(cells),source(cells),temperature(cells),rhocp(cells),vol(cells),fluid(cells))
  allocate(ex(dims(1)+1),ey(dims(2)+1),ez(dims(3)+1),adv(cells),div(cells),through(cells),outgoing(cells),old(cells))
  read(unit,iostat=ios)row,col,g,cap,bc,source,temperature,rhocp,vol,fluid,ex,ey,ez,inflow
  close(unit)
  if(ios/=0)error stop 'Truncated thermal bundle'
  if(maxval(abs(ex-X(1:N1M+1)*length_scale))>1d-10*length_scale.or. &
     maxval(abs(ey-Y(1:N2M+1)*length_scale))>1d-10*length_scale.or. &
     maxval(abs(ez-Z(1:N3M+1)*length_scale))>1d-10*length_scale)error stop 'Thermal/LICA coordinate arrays differ'
  do k=1,dims(3)
   do j=1,dims(2)
    do i=1,dims(1)
     n=index_of(i,j,k);phi=rotor_sdf(XMP(i),YMP(j),ZMP(k))
     if((phi>1d-10).neqv.(fluid(n)==1))error stop 'Thermal/LICA cell material masks differ'
    enddo
   enddo
  enddo
  thermal_time=TIME*time_scale
  inquire(file='thermal_restart.bin',exist=restart_exists)
  if(restart_exists)then
   open(newunit=unit,file='thermal_restart.bin',access='stream',form='unformatted',status='old',convert='little_endian')
   read(unit,iostat=ios)magic,rsignature,rdims,step,rtime,temperature
   close(unit)
   if(ios/=0.or.magic/='LICARST1'.or.rsignature/=signature.or.any(rdims/=dims))error stop 'Invalid thermal restart'
   if(abs(rtime-thermal_time)>1d-10*max(1d0,abs(rtime)))error stop 'Thermal/flow restart times differ'
  else
   if(abs(thermal_time)>1d-12)error stop 'Flow restart requires a matching thermal restart'
  endif
  open(newunit=unit,file='thermal_history.csv',status='replace')
  write(unit,'(A)')'step,time_s,min_K,max_K,external_W,energy_defect_J,flux_defect,linear_iterations'
  close(unit)
  call lica_thermal_output()
 end subroutine

 integer function index_of(i,j,k)result(n)
  integer,intent(in)::i,j,k
  n=i+dims(1)*((j-1)+dims(2)*(k-1))
 end function

 subroutine inner_face(a,b,q)
  integer,intent(in)::a,b
  real(c_double),intent(in)::q
  real(c_double)::heat
  if(fluid(a)/=1.or.fluid(b)/=1)return
  if(abs(rhocp(a)/rhocp(b)-1d0)>1d-12)error stop 'Variable-fluid heat capacity not supported by thermal advection'
  heat=q*rhocp(a)*merge(temperature(a),temperature(b),q>=0)
  adv(a)=adv(a)-heat;adv(b)=adv(b)+heat
  div(a)=div(a)+q;div(b)=div(b)-q
  through(a)=through(a)+abs(q);through(b)=through(b)+abs(q)
  outgoing(a)=outgoing(a)+max(q,0d0);outgoing(b)=outgoing(b)+max(-q,0d0)
 end subroutine

 subroutine boundary_face(a,face,q)
  integer,intent(in)::a,face
  real(c_double),intent(in)::q
  real(c_double)::t
  if(fluid(a)/=1)return
  t=temperature(a)
  if(q<0)then
   if(inflow(face)<=0)error stop 'Thermal inlet/backflow temperature unspecified'
   t=inflow(face)
  endif
  adv(a)=adv(a)-q*rhocp(a)*t;div(a)=div(a)+q
  through(a)=through(a)+abs(q);outgoing(a)=outgoing(a)+max(q,0d0)
 end subroutine

 subroutine calculate_advection()
  integer::i,j,k,n
  real(c_double)::area,scale
  adv=0;div=0;through=0;outgoing=0;scale=length_scale/time_scale
  do k=1,dims(3)
   do j=1,dims(2)
    area=(ey(j+1)-ey(j))*(ez(k+1)-ez(k))
    call boundary_face(index_of(1,j,k),1,-U(1,j,k)*scale*area)
    call boundary_face(index_of(int(dims(1)),j,k),2,U(dims(1)+1,j,k)*scale*area)
    do i=1,dims(1)-1
     call inner_face(index_of(i,j,k),index_of(i+1,j,k),U(i+1,j,k)*scale*area)
    enddo
   enddo
  enddo
  do k=1,dims(3)
   do i=1,dims(1)
    area=(ex(i+1)-ex(i))*(ez(k+1)-ez(k))
    call boundary_face(index_of(i,1,k),3,-V(i,1,k)*scale*area)
    call boundary_face(index_of(i,int(dims(2)),k),4,V(i,dims(2)+1,k)*scale*area)
    do j=1,dims(2)-1
     call inner_face(index_of(i,j,k),index_of(i,j+1,k),V(i,j+1,k)*scale*area)
    enddo
   enddo
  enddo
  do j=1,dims(2)
   do i=1,dims(1)
    area=(ex(i+1)-ex(i))*(ey(j+1)-ey(j))
    call boundary_face(index_of(i,j,1),5,-W(i,j,1)*scale*area)
    call boundary_face(index_of(i,j,int(dims(3))),6,W(i,j,dims(3)+1)*scale*area)
    do k=1,dims(3)-1
     call inner_face(index_of(i,j,k),index_of(i,j,k+1),W(i,j,k+1)*scale*area)
    enddo
   enddo
  enddo
 end subroutine

 subroutine lica_thermal_advance(dt_native)
  real(c_double),intent(in)::dt_native
  real(c_double)::remaining,dt,cfl,defect,external,flux_defect,res
  integer(c_int)::iterations,info
  integer::i,unit
  if(.not.enabled)return
  if(abs(omega_now)>1d-14)error stop 'Moving thermal boundaries are not yet supported'
  remaining=dt_native*time_scale
  do while(remaining>1d-14*dt_native*time_scale)
   call calculate_advection()
   flux_defect=maxval(abs(div))/max(maxval(through),1d-30)
   if(flux_defect>1d-6)error stop 'LICA thermal-face mass flux is not conservative; review IBM coupling'
   cfl=huge(1d0)
   do i=1,cells
    if(outgoing(i)>0)cfl=min(cfl,vol(i)/outgoing(i))
   enddo
   dt=min(remaining,.8d0*cfl);old=temperature
   call thermal_be(cells,nnz,row,col,g,cap,bc,source+adv,dt,temperature,1d-11,5000_c_int,iterations,res,info)
   if(info/=0)error stop 'LICA thermal linear solve failed'
   external=sum(source+adv-bc*temperature)
   defect=sum(cap*(temperature-old))-dt*external
   thermal_time=thermal_time+dt;remaining=remaining-dt
   open(newunit=unit,file='thermal_history.csv',position='append',status='old')
   write(unit,'(I0,6(",",ES24.15),",",I0)')NTIME,thermal_time,minval(temperature),maxval(temperature),external,defect,flux_defect,iterations
   close(unit)
  enddo
 end subroutine

 subroutine lica_thermal_output()
  integer::unit
  character(64)::name
  if(.not.enabled)return
  write(name,'("thermal_",I9.9,".bin")')NTIME
  open(newunit=unit,file=trim(name),access='stream',form='unformatted',status='replace',convert='little_endian')
  write(unit)'LICATMP1',signature,dims,int(NTIME,int64),thermal_time,temperature
  close(unit)
 end subroutine

 subroutine lica_thermal_finalize()
  integer::unit
  if(.not.enabled)return
  call lica_thermal_output()
  open(newunit=unit,file='thermal_restart.bin',access='stream',form='unformatted',status='replace',convert='little_endian')
  write(unit)'LICARST1',signature,dims,int(NTIME,int64),thermal_time,temperature
  close(unit)
 end subroutine
end module
