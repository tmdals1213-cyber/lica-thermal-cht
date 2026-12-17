! Native RANS channel: periodic/open x, periodic z, no-slip planar y walls.
! Cell-centred k/omega transport uses actual staggered LICA velocities in SI.
! This geometry-specific bridge does not enable arbitrary immersed RANS walls.
module lica_rans_channel
 use iso_c_binding
 use ieee_arithmetic,only:ieee_is_finite
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,X,Y,Z,ILES,IPX,IPZ,IBMON,SDY,SDZ,VVDY,VVDZ
 use mod_flowarray,only:U,V,W,TNU,TNUX,TNUY,TNUZ
 use scalar_transport,only:fv_scalar_step,fv_scalar_step_profiles
 use sst2003m_core,only:sst2003m_evaluate
 implicit none
 real(c_double),allocatable::tke(:),omega(:),closure(:,:),distance(:),rho_array(:),nu_array(:),prt_array(:)
 real(c_double),allocatable::ex(:),ey(:),ez(:),gu(:,:,:),cross(:),uc(:,:),gradk(:,:),gradw(:,:)
 real(c_double),allocatable::vx(:,:,:),vy(:,:,:),vz(:,:,:)
 real(c_double),allocatable::inlet_velocity(:,:,:),inlet_tke(:,:),inlet_omega(:,:)
 real(c_double),allocatable::outlet_tke(:,:),outlet_omega(:,:)
 real(c_double)::length_scale,time_scale,speed_scale,viscosity,omega_wall(2),last_flux_defect,last_linear_residual
 integer(c_int)::nc,dims(3)
 logical::active=.false.
contains
 subroutine rans_channel_initialize(model,length,time,nu,rho,inflow_u,inflow_k,inflow_omega,outflow_k,outflow_omega)
  character(*),intent(in)::model
  real(c_double),intent(in)::length,time,nu,rho
  real(c_double),intent(in),optional::inflow_u(:,:),inflow_k(:,:),inflow_omega(:,:)
  real(c_double),intent(in),optional::outflow_k(:,:),outflow_omega(:,:)
  integer::i,j,k,n
  if(model/='SST-2003m')error stop 'Native RANS fixture supports explicitly selected SST-2003m only'
  if((IPX/=0.and.IPX/=1).or.IPZ/=1.or.IBMON/=0)error stop 'Native RANS channel requires open/periodic x, periodic z and no immersed bodies'
  if(IPX==0)then
   if(.not.present(inflow_u).or..not.present(inflow_k).or..not.present(inflow_omega))error stop 'Open SST requires explicit inlet U/k/omega profiles'
   if(any(shape(inflow_u)/=[N2M,N3M]).or.any(shape(inflow_k)/=[N2M,N3M]).or.any(shape(inflow_omega)/=[N2M,N3M]))error stop 'Open SST inlet shape mismatch'
   if(any(inflow_k<=0).or.any(inflow_omega<=0))error stop 'Open SST requires positive inlet scales'
   if(.not.all(ieee_is_finite(inflow_u)).or..not.all(ieee_is_finite(inflow_k)).or..not.all(ieee_is_finite(inflow_omega)))error stop 'Nonfinite SST inlet'
   allocate(inlet_velocity(3,N2M,N3M),inlet_tke(N2M,N3M),inlet_omega(N2M,N3M))
   inlet_velocity=0;inlet_velocity(1,:,:)=inflow_u;inlet_tke=inflow_k;inlet_omega=inflow_omega
   if(present(outflow_k).neqv.present(outflow_omega))error stop 'Supply both outlet backflow scales or neither'
   if(present(outflow_k))then
    if(any(shape(outflow_k)/=[N2M,N3M]).or.any(shape(outflow_omega)/=[N2M,N3M]))error stop 'Outlet backflow shape mismatch'
    if(.not.all(ieee_is_finite(outflow_k)).or..not.all(ieee_is_finite(outflow_omega)))error stop 'Nonfinite outlet backflow scales'
    if(any(outflow_k<=0).or.any(outflow_omega<=0))error stop 'Outlet backflow scales must be positive'
    allocate(outlet_tke(N2M,N3M),outlet_omega(N2M,N3M));outlet_tke=outflow_k;outlet_omega=outflow_omega
   endif
  endif
  if(min(length,time,nu,rho)<=0)error stop 'Invalid physical scale or property'
  length_scale=length;time_scale=time;speed_scale=length/time;viscosity=nu
  dims=[int(N1M,c_int),int(N2M,c_int),int(N3M,c_int)];nc=product(dims)
  allocate(tke(nc),omega(nc),closure(14,nc),distance(nc),rho_array(nc),nu_array(nc),prt_array(nc))
  allocate(ex(N1),ey(N2),ez(N3),gu(3,3,nc),cross(nc),uc(3,nc),gradk(3,nc),gradw(3,nc))
  allocate(vx(N1,N2M,N3M),vy(N1M,N2,N3M),vz(N1M,N2M,N3))
  ex=X(1:N1)*length;ey=Y(1:N2)*length;ez=Z(1:N3)*length
  rho_array=rho;nu_array=nu;prt_array=.9d0
  omega_wall=[60d0*nu/(.075d0*(.5d0*(ey(2)-ey(1)))**2),60d0*nu/(.075d0*(.5d0*(ey(N2)-ey(N2M)))**2)]
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=cell(i,j,k);distance(n)=min(.5d0*(ey(j+1)+ey(j))-ey(1),ey(N2)-.5d0*(ey(j+1)+ey(j)))
    enddo
   enddo
  enddo
  tke=1d-6;omega=1d0;active=.true.
  ! Compatibility switch for the original variable-stress operators ONLY.
  ! No SGS model/filter is invoked; the public model selector above is distinct.
  ILES=1
 end subroutine

 subroutine rans_channel_closure()
  integer::i,j,k,n,c,a
  integer(c_int)::info
  real(c_double),allocatable::gradient(:,:)
  if(.not.active)error stop 'RANS model was not selected'
  if(any(tke<0).or.any(omega<=0))error stop 'Invalid RANS scales; no silent clipping'
  vx=U(1:N1,1:N2M,1:N3M)*speed_scale
  vy=V(1:N1M,1:N2,1:N3M)*speed_scale
  vz=W(1:N1M,1:N2M,1:N3)*speed_scale
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=cell(i,j,k)
     uc(:,n)=[.5d0*(vx(i+1,j,k)+vx(i,j,k)),.5d0*(vy(i,j+1,k)+vy(i,j,k)),.5d0*(vz(i,j,k+1)+vz(i,j,k))]
    enddo
   enddo
  enddo
  allocate(gradient(3,nc))
  do c=1,3
   if(IPX==1)then
    call scalar_gradient(uc(c,:),[0d0,0d0],gradient)
   else
    call scalar_gradient(uc(c,:),[0d0,0d0],gradient,inlet_velocity(c,:,:))
   endif
   do a=1,3
    gu(c,a,:)=gradient(a,:)
   enddo
  enddo
  ! Normal derivatives retain the original staggered divergence exactly.
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=cell(i,j,k)
     gu(1,1,n)=(vx(i+1,j,k)-vx(i,j,k))/(ex(i+1)-ex(i))
     gu(2,2,n)=(vy(i,j+1,k)-vy(i,j,k))/(ey(j+1)-ey(j))
     gu(3,3,n)=(vz(i,j,k+1)-vz(i,j,k))/(ez(k+1)-ez(k))
    enddo
   enddo
  enddo
  if(IPX==1)then
   call scalar_gradient(tke,[0d0,0d0],gradk);call scalar_gradient(omega,omega_wall,gradw)
  elseif(allocated(outlet_tke))then
   call scalar_gradient(tke,[0d0,0d0],gradk,inlet_tke,outlet_tke)
   call scalar_gradient(omega,omega_wall,gradw,inlet_omega,outlet_omega)
  else
   call scalar_gradient(tke,[0d0,0d0],gradk,inlet_tke);call scalar_gradient(omega,omega_wall,gradw,inlet_omega)
  endif
  cross=sum(gradk*gradw,dim=1)
  call sst2003m_evaluate(nc,rho_array,nu_array,tke,omega,distance,gu,cross,prt_array,closure,info)
  if(info/=0)error stop 'Native SST closure rejected its inputs'
  TNU=0d0
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     TNU(i,j,k)=closure(1,cell(i,j,k))/(length_scale*speed_scale)
    enddo
   enddo
  enddo
  call NUTINTERPOL
  if(IPX==0)then
   ! The original inlet edge viscosities were left zero. At this fluid opening
   ! extrapolate the adjacent cell viscosity, with the original tangential
   ! distance-weighted arithmetic interpolation. Wall-edge viscosity stays zero.
   TNU(0,:,:)=TNU(1,:,:)
   do k=1,N3M
    do j=1,N2M
     TNUY(1,j,k)=.5d0*VVDZ(k)*(SDZ(k-1)*TNU(1,j,k)+SDZ(k)*TNU(1,j,k-1))
    enddo
    do j=2,N2M
     TNUZ(1,j,k)=.5d0*VVDY(j)*(SDY(j-1)*TNU(1,j,k)+SDY(j)*TNU(1,j-1,k))
    enddo
   enddo
   TNUY(1,:,N3)=TNUY(1,:,1);TNUZ(1,:,N3)=TNUZ(1,:,1)
  endif
 end subroutine

 subroutine rans_channel_advance(dt_si)
  real(c_double),intent(in)::dt_si
  real(c_double),allocatable::source(:),loss(:),diff(:),newk(:),neww(:)
  real(c_double)::limit,flux,linear,values(6),boundary_diff(6)
  integer(c_int)::info,iterations,periodic(3),kind(6)
  periodic=[1_c_int,0_c_int,1_c_int];kind=[0_c_int,0_c_int,1_c_int,1_c_int,0_c_int,0_c_int]
  values=0;boundary_diff=viscosity
  call rans_channel_closure()
  allocate(source(nc),loss(nc),diff(nc),newk(nc),neww(nc));newk=tke;neww=omega
  source=closure(8,:);loss=.09d0*omega;diff=viscosity+closure(4,:)*closure(1,:)
  if(IPX==1)then
   call fv_scalar_step(dims(1),dims(2),dims(3),ex,ey,ez,periodic,kind,values,boundary_diff, &
      vx,vy,vz,diff,source,loss,dt_si,newk,1d-10,10000_c_int,limit,flux,linear,iterations,info)
  elseif(allocated(outlet_tke))then
   call open_scalar_step(diff,source,loss,dt_si,newk,inlet_tke,[0d0,0d0],limit,flux,linear,iterations,info,outlet_tke)
  else
   call open_scalar_step(diff,source,loss,dt_si,newk,inlet_tke,[0d0,0d0],limit,flux,linear,iterations,info)
  endif
  if(info/=0)then
   write(*,*)'k transport rejection:',info,' dt limit:',limit,' flux:',flux,' linear:',linear
   if(IPX==0)write(*,*)'Outlet velocity min/max, reverse faces:',minval(vx(N1,:,:)),maxval(vx(N1,:,:)),count(vx(N1,:,:)<0)
   error stop 'Native k transport failed'
  endif
  last_flux_defect=flux;last_linear_residual=linear
  source=closure(9,:)+max(closure(12,:),0d0)
  loss=closure(6,:)*omega+max(-closure(12,:),0d0)/omega
  diff=viscosity+closure(5,:)*closure(1,:);values(3:4)=omega_wall
  if(IPX==1)then
   call fv_scalar_step(dims(1),dims(2),dims(3),ex,ey,ez,periodic,kind,values,boundary_diff, &
      vx,vy,vz,diff,source,loss,dt_si,neww,1d-10,10000_c_int,limit,flux,linear,iterations,info)
  elseif(allocated(outlet_omega))then
   call open_scalar_step(diff,source,loss,dt_si,neww,inlet_omega,omega_wall,limit,flux,linear,iterations,info,outlet_omega)
  else
   call open_scalar_step(diff,source,loss,dt_si,neww,inlet_omega,omega_wall,limit,flux,linear,iterations,info)
  endif
  if(info/=0)then
   write(*,*)'omega transport rejection:',info,' dt limit:',limit,' flux:',flux,' linear:',linear
   error stop 'Native omega transport failed'
  endif
  last_flux_defect=max(last_flux_defect,flux);last_linear_residual=max(last_linear_residual,linear)
  if(any(newk<=0).or.any(neww<=0))error stop 'Nonpositive RANS result; no silent clipping'
  tke=newk;omega=neww
  call rans_channel_closure()
 end subroutine

 subroutine open_scalar_step(diff,source,loss,dt_si,field,inlet,wall,limit,flux,linear,iterations,info,outlet)
  real(c_double),intent(in)::diff(nc),source(nc),loss(nc),dt_si,inlet(N2M,N3M),wall(2)
  real(c_double),intent(inout)::field(nc)
  real(c_double),intent(in),optional::outlet(N2M,N3M)
  real(c_double),intent(out)::limit,flux,linear
  integer(c_int),intent(out)::iterations,info
  real(c_double),allocatable::values(:),boundary_diff(:)
  integer::nb,j,k,offset
  integer(c_int)::kind(6)
  nb=2*(N2M*N3M+N1M*N3M+N1M*N2M)
  allocate(values(nb),boundary_diff(nb));values=0;boundary_diff=viscosity
  kind=[1_c_int,0_c_int,1_c_int,1_c_int,0_c_int,0_c_int]
  if(present(outlet))then
   ! Known external fluid supplies only incoming advective values. Diffusive
   ! flux stays zero at this opening, including during ordinary outflow.
   kind(2)=1_c_int;offset=N2M*N3M
   values(offset+1:2*offset)=reshape(outlet,[offset]);boundary_diff(offset+1:2*offset)=0
  endif
  do k=1,N3M
   do j=1,N2M
    values(j+N2M*(k-1))=inlet(j,k)
    boundary_diff(j+N2M*(k-1))=diff(cell(1,j,k))
   enddo
  enddo
  offset=2*N2M*N3M
  values(offset+1:offset+N1M*N3M)=wall(1)
  values(offset+N1M*N3M+1:offset+2*N1M*N3M)=wall(2)
  call fv_scalar_step_profiles(dims(1),dims(2),dims(3),ex,ey,ez,[0_c_int,0_c_int,1_c_int], &
      kind,values,boundary_diff, &
      vx,vy,vz,diff,source,loss,dt_si,field,1d-10,10000_c_int,limit,flux,linear,iterations,info)
 end subroutine

 subroutine scalar_gradient(field,wall,gradient,inlet,outlet)
  real(c_double),intent(in)::field(nc),wall(2)
  real(c_double),intent(out)::gradient(3,nc)
  real(c_double),intent(in),optional::inlet(:,:)
  real(c_double),intent(in),optional::outlet(:,:)
  integer::i,j,k,n,a,loc(3),minus(3),plus(3),shape3(3)
  real(c_double)::fm,fp,h0,hm,hp,dl,dr
  shape3=dims
  if(IPX==0.and..not.present(inlet))error stop 'Missing open gradient inlet data'
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=cell(i,j,k);loc=[i,j,k]
     do a=1,3
      minus=loc;plus=loc;minus(a)=loc(a)-1;plus(a)=loc(a)+1
      h0=width(a,loc(a))
      if(a==2.and.loc(a)==1)then
       fm=wall(1);dl=.5d0*h0
      elseif(a==1.and.IPX==0.and.loc(a)==1)then
       fm=inlet(j,k);dl=.5d0*h0
      else
       minus(a)=modulo(minus(a)-1,shape3(a))+1;fm=field(cell(minus(1),minus(2),minus(3)))
       dl=.5d0*(h0+width(a,minus(a)))
      endif
      if(a==2.and.loc(a)==shape3(a))then
       fp=wall(2);dr=.5d0*h0
      elseif(a==1.and.IPX==0.and.loc(a)==shape3(a))then
       ! Mirrored equal-value ghost cell gives zero gradient at the outlet face.
       fp=field(n);dr=h0
       if(present(outlet))then
        if(vx(N1,j,k)<0)then
         fp=outlet(j,k);dr=.5d0*h0
        endif
       endif
      else
       plus(a)=modulo(plus(a)-1,shape3(a))+1;fp=field(cell(plus(1),plus(2),plus(3)))
       dr=.5d0*(h0+width(a,plus(a)))
      endif
      gradient(a,n)=-dr/(dl*(dl+dr))*fm+(dr-dl)/(dl*dr)*field(n)+dl/(dr*(dl+dr))*fp
     enddo
    enddo
   enddo
  enddo
 end subroutine

 integer function cell(i,j,k)result(n)
  integer,intent(in)::i,j,k
  n=i+N1M*(j-1+N2M*(k-1))
 end function
 real(c_double) function width(axis,index)result(h)
  integer,intent(in)::axis,index
  select case(axis)
   case(1);h=ex(index+1)-ex(index)
   case(2);h=ey(index+1)-ey(index)
   case(3);h=ez(index+1)-ez(index)
  end select
 end function
end module
