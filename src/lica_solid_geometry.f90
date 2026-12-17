! Whole-cell stationary body hook for isolated LICA finite-fin integration.
! Original momentum equations/ADI are retained; per-stencil ghost values and
! eliminated wall rows enforce zero tangential velocity at represented walls.
module lica_solid_geometry
 use iso_c_binding
 use ieee_arithmetic,only:ieee_is_finite
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,M1,M2,M3,X,Y,Z,IPX,IPZ,ACOEFI
 use mod_flowarray,only:U,V,W,RHS1,RK3XO,RK3YO,RK3ZO,TNUX,TNUY,TNUZ
 implicit none
 logical::solid_geometry_active=.false.
 integer(c_int),allocatable::fluid_mask(:)
 real(c_double),allocatable::wall_distance(:)
 integer,allocatable::cells(:,:,:)
 real(c_double)::solid_length_scale,solid_viscosity
contains
 subroutine solid_initialize(length,nu)
  real(c_double),intent(in)::length,nu
  integer::unit,dims(3),i,j,k,n
  logical::exists
  inquire(file='native_geometry.dat',exist=exists)
  if(.not.exists)return
  if(IPX/=0.or.IPZ/=1)error stop 'Solid geometry currently requires x openings and periodic z'
  open(newunit=unit,file='native_geometry.dat',status='old');read(unit,*)dims
  if(any(dims/=[N1M,N2M,N3M]))error stop 'Native geometry dimensions differ'
  allocate(fluid_mask(N1M*N2M*N3M),wall_distance(N1M*N2M*N3M),cells(N1M,N2M,N3M))
  do n=1,size(fluid_mask)
   read(unit,*)fluid_mask(n),wall_distance(n)
  enddo
  close(unit)
  if(any(fluid_mask<0).or.any(fluid_mask>1).or..not.any(fluid_mask==1))error stop 'Invalid fluid mask'
  if(any(wall_distance<=0).or..not.all(ieee_is_finite(wall_distance)))error stop 'Invalid wall distances'
  cells=reshape(fluid_mask,shape(cells));solid_geometry_active=any(fluid_mask==0)
  solid_length_scale=length;solid_viscosity=nu
 end subroutine

 logical function fluid_cell(i,j,k)result(ok)
  integer,intent(in)::i,j,k
  integer::ii,kk
  ok=.false.
  if(j<1.or.j>N2M)return
  ii=max(1,min(N1M,i));kk=modulo(k-1,N3M)+1
  ok=cells(ii,j,kk)==1
 end function

 logical function face_allowed(c,i,j,k)result(ok)
  integer,intent(in)::c,i,j,k
  select case(c)
  case(1);ok=fluid_cell(i-1,j,k).and.fluid_cell(i,j,k)
  case(2);ok=fluid_cell(i,j-1,k).and.fluid_cell(i,j,k)
  case(3);ok=fluid_cell(i,j,k-1).and.fluid_cell(i,j,k)
  end select
 end function

 real(c_double) function raw_velocity(c,i,j,k)result(value)
  integer,intent(in)::c,i,j,k
  select case(c)
  case(1);value=U(i,j,k)
  case(2);value=V(i,j,k)
  case(3);value=W(i,j,k)
  end select
 end function

 real(c_double) function mesh_width(axis,index)result(h)
  integer,intent(in)::axis,index
  integer::kk
  select case(axis)
  case(1);h=X(index+1)-X(index)
  case(2);h=Y(index+1)-Y(index)
  case(3);kk=modulo(index-1,N3M)+1;h=Z(kk+1)-Z(kk)
  end select
 end function

 logical function internal_sample(c,loc)result(ok)
  integer,intent(in)::c,loc(3)
  ! External prescribed boundary entries are physical face values, not ghosts.
  ok=loc(1)>=1.and.loc(1)<=N1M.and.loc(2)>=1.and.loc(2)<=N2M
  if(c==1)ok=loc(1)>=1.and.loc(1)<=N1.and.loc(2)>=1.and.loc(2)<=N2M
  if(c==2)ok=loc(1)>=1.and.loc(1)<=N1M.and.loc(2)>=1.and.loc(2)<=N2
 end function

 real(c_double) function solid_sample(c,i,j,k,ic,jc,kc)result(value)
  integer,intent(in)::c,i,j,k,ic,jc,kc
  integer::loc(3),centre(3),axis
  value=raw_velocity(c,i,j,k)
  if(.not.solid_geometry_active)return
  if(.not.face_allowed(c,ic,jc,kc))then
   value=0;return
  endif
  loc=[i,j,k];centre=[ic,jc,kc]
  if(.not.internal_sample(c,loc))return
  if(face_allowed(c,i,j,k))return
  value=0
  do axis=1,3
   if(loc(axis)==centre(axis))cycle
   if(axis/=c)value=-mesh_width(axis,loc(axis))/mesh_width(axis,centre(axis))*raw_velocity(c,ic,jc,kc)
  enddo
 end function

 subroutine solid_adi_row(c,axis,i,j,k,lo,diag,hi,rhs)
  integer,intent(in)::c,axis,i,j,k
  real(c_double),intent(inout)::lo,diag,hi,rhs
  integer::loc(3),other(3),side
  real(c_double)::coefficient,ratio
  if(.not.solid_geometry_active)return
  if(.not.face_allowed(c,i,j,k))then
   lo=0;hi=0;diag=ACOEFI;rhs=0;return
  endif
  loc=[i,j,k]
  do side=-1,1,2
   other=loc;other(axis)=other(axis)+side
   if(.not.internal_sample(c,other))cycle
   if(face_allowed(c,other(1),other(2),other(3)))cycle
   coefficient=lo
   if(side==1)coefficient=hi
   ratio=0
   if(axis/=c)ratio=mesh_width(axis,other(axis))/mesh_width(axis,loc(axis))
   diag=diag-coefficient*ratio
   if(side==-1)lo=0
   if(side==1)hi=0
  enddo
 end subroutine

 subroutine solid_enforce()
  integer::i,j,k
  if(.not.solid_geometry_active)return
  do k=1,N3M
   do j=1,N2M
    do i=1,N1
     if(.not.face_allowed(1,i,j,k))U(i,j,k)=0
    enddo
   enddo
   do j=1,N2
    do i=1,N1M
     if(.not.face_allowed(2,i,j,k))V(i,j,k)=0
    enddo
   enddo
  enddo
  do k=1,N3
   do j=1,N2M
    do i=1,N1M
     if(.not.face_allowed(3,i,j,k))W(i,j,k)=0
    enddo
   enddo
  enddo
  U(:,:,0)=U(:,:,N3M);U(:,:,N3)=U(:,:,1)
  V(:,:,0)=V(:,:,N3M);V(:,:,N3)=V(:,:,1);W(:,:,0)=W(:,:,N3M);W(:,:,N3)=W(:,:,1)
 end subroutine

 subroutine solid_rhs_zero()
  integer::i,j,k
  if(.not.solid_geometry_active)return
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     if(.not.face_allowed(1,i,j,k))then
      RHS1(i,j,k,1)=0;RK3XO(i,j,k)=0
     endif
     if(.not.face_allowed(2,i,j,k))then
      RHS1(i,j,k,2)=0;RK3YO(i,j,k)=0
     endif
     if(.not.face_allowed(3,i,j,k))then
      RHS1(i,j,k,3)=0;RK3ZO(i,j,k)=0
     endif
    enddo
   enddo
  enddo
 end subroutine

 subroutine solid_edge_viscosity()
  integer::i,j,k
  if(.not.solid_geometry_active)return
  do k=1,N3
   do j=1,N2
    do i=1,N1
     if(.not.(fluid_cell(i,j-1,k-1).and.fluid_cell(i,j,k-1).and.fluid_cell(i,j-1,k).and.fluid_cell(i,j,k)))TNUX(i,j,k)=0
     if(.not.(fluid_cell(i-1,j,k-1).and.fluid_cell(i,j,k-1).and.fluid_cell(i-1,j,k).and.fluid_cell(i,j,k)))TNUY(i,j,k)=0
     if(.not.(fluid_cell(i-1,j-1,k).and.fluid_cell(i,j-1,k).and.fluid_cell(i-1,j,k).and.fluid_cell(i,j,k)))TNUZ(i,j,k)=0
    enddo
   enddo
  enddo
 end subroutine

 subroutine solid_scalar_gradient(field,wall,gradient,inlet,outlet)
  real(c_double),intent(in)::field(:),wall(2)
  real(c_double),intent(out)::gradient(:,:)
  real(c_double),intent(in),optional::inlet(:,:),outlet(:,:)
  integer::i,j,k,n,axis,side,loc(3),other(3),shape3(3),neighbor
  real(c_double)::value(2),d(2),h
  logical::omega_field
  shape3=[N1M,N2M,N3M];gradient=0;omega_field=all(wall>0)
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=i+N1M*(j-1+N2M*(k-1));if(fluid_mask(n)==0)cycle
     loc=[i,j,k]
     do axis=1,3
      h=mesh_width(axis,loc(axis))*solid_length_scale
      do side=1,2
       other=loc;other(axis)=other(axis)+2*side-3
       d(side)=h*.5d0
       if(axis==2.and.(other(axis)<1.or.other(axis)>shape3(axis)))then
        value(side)=wall(side)
       elseif(axis==1.and.other(axis)<1)then
        if(.not.present(inlet))error stop 'Masked gradient inlet missing'
        value(side)=inlet(j,k)
       elseif(axis==1.and.other(axis)>shape3(axis))then
        value(side)=field(n);d(side)=h
        if(present(outlet))then
         if(U(N1,j,k)<0)then
          value(side)=outlet(j,k);d(side)=h*.5d0
         endif
        endif
       else
        other(axis)=modulo(other(axis)-1,shape3(axis))+1
        neighbor=other(1)+N1M*(other(2)-1+N2M*(other(3)-1))
        if(fluid_mask(neighbor)==0)then
         value(side)=0
         if(omega_field)value(side)=60d0*solid_viscosity/(.075d0*d(side)**2)
        else
         value(side)=field(neighbor);d(side)=.5d0*(h+mesh_width(axis,other(axis))*solid_length_scale)
        endif
       endif
      enddo
      gradient(axis,n)=-d(2)/(d(1)*(d(1)+d(2)))*value(1)+(d(2)-d(1))/(d(1)*d(2))*field(n)+d(1)/(d(2)*(d(1)+d(2)))*value(2)
     enddo
    enddo
   enddo
  enddo
 end subroutine
end module
