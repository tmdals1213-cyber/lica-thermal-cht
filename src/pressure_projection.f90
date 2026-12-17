! SI staggered rectilinear pressure projection on fixed grids.
! Optional whole-cell fluid mask excludes solids and blocks wall-normal faces.
! Tangential no-slip momentum and turbulence wall treatment are separate duties.
! Zero pressure-normal derivative preserves a prescribed normal velocity;
! pressure Dirichlet data permit the outlet velocity to be corrected.
! This reusable kernel is not yet the general LICA momentum boundary bridge.
module pressure_projection
 use iso_c_binding
 use ieee_arithmetic,only:ieee_is_finite
 use thermal_core,only:thermal_be_flux,multiply_flux
 implicit none
 ! Use software quad precision, not x87 extended precision: this Windows host
 ! was measured to round kind-10 arithmetic to the double control-word setting.
 integer,parameter::pressure_work_kind=selected_real_kind(30,4000)
contains
 subroutine project_velocity(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,dt,rho, &
     vx,vy,vz,pressure,tolerance,maxiter,linear_residual,div_before,div_after,net_before,net_after,iterations,info) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),value::dt,rho,tolerance
  real(c_double),intent(inout)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(out)::pressure(nx*ny*nz),linear_residual,div_before,div_after,net_before,net_after
  integer(c_int),intent(out)::iterations,info
  call project_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,dt,rho,vx,vy,vz,pressure,tolerance,maxiter, &
      linear_residual,div_before,div_after,net_before,net_after,iterations,info)
 end subroutine

 subroutine project_masked_velocity(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,dt,rho, &
     vx,vy,vz,pressure,tolerance,maxiter,linear_residual,div_before,div_after,net_before,net_after,iterations,info,fluid) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6),fluid(nx*ny*nz)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),value::dt,rho,tolerance
  real(c_double),intent(inout)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(out)::pressure(nx*ny*nz),linear_residual,div_before,div_after,net_before,net_after
  integer(c_int),intent(out)::iterations,info
  call project_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,dt,rho,vx,vy,vz,pressure,tolerance,maxiter, &
      linear_residual,div_before,div_after,net_before,net_after,iterations,info,fluid)
 end subroutine

 subroutine project_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,dt,rho, &
     vx,vy,vz,pressure,tolerance,maxiter,linear_residual,div_before,div_after,net_before,net_after,iterations,info,fluid)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),value::dt,rho,tolerance
  real(c_double),intent(inout)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(out)::pressure(nx*ny*nz),linear_residual,div_before,div_after,net_before,net_after
  integer(c_int),intent(out)::iterations,info
  integer(c_int),intent(in),optional::fluid(nx*ny*nz)
  logical,allocatable::active(:)
  integer(c_int),allocatable::row(:),col(:)
  real(c_double),allocatable::g(:),volume(:),bcdiag(:),rhs(:)
  real(pressure_work_kind),allocatable::precise_pressure(:)
  integer::n,i,j,k,c,a,s,side,neighbor,nnz,loc(3),other(3),shape3(3),nb
  real(c_double)::h(3),area,weight,net,compat,scale,gradient
  logical::has_dirichlet
  info=0;iterations=0;linear_residual=0;div_before=0;div_after=0;net_before=0;net_after=0;pressure=0
  if(min(nx,ny,nz)<1.or.dt<=0.or.rho<=0.or.tolerance<=0.or.maxiter<1)then
   info=-1;return
  endif
  if(any(ex(2:)<=ex(:nx)).or.any(ey(2:)<=ey(:ny)).or.any(ez(2:)<=ez(:nz)))then
   info=-2;return
  endif
  if(any(periodic<0).or.any(periodic>1).or.any(bc_kind<0).or.any(bc_kind>1))then
   info=-3;return
  endif
  if(.not.all(ieee_is_finite(ex)).or..not.all(ieee_is_finite(ey)).or..not.all(ieee_is_finite(ez)).or. &
     .not.all(ieee_is_finite(vx)).or..not.all(ieee_is_finite(vy)).or..not.all(ieee_is_finite(vz)).or. &
     .not.all(ieee_is_finite(bc_value)).or..not.ieee_is_finite(dt).or..not.ieee_is_finite(rho).or..not.ieee_is_finite(tolerance))then
   info=-4;return
  endif
  scale=max(maxval(abs(vx)),maxval(abs(vy)),maxval(abs(vz)),1d-30)
  if(periodic(1)==1)then
   if(maxval(abs(vx(1,:,:)-vx(nx+1,:,:)))>1d-12*scale)then
    info=-5;return
   endif
  endif
  if(periodic(2)==1)then
   if(maxval(abs(vy(:,1,:)-vy(:,ny+1,:)))>1d-12*scale)then
    info=-5;return
   endif
  endif
  if(periodic(3)==1)then
   if(maxval(abs(vz(:,:,1)-vz(:,:,nz+1)))>1d-12*scale)then
    info=-5;return
   endif
  endif
  n=nx*ny*nz;shape3=[nx,ny,nz];nnz=0;has_dirichlet=.false.
  allocate(active(n));active=.true.
  if(present(fluid))then
   if(any(fluid<0).or.any(fluid>1).or..not.any(fluid==1))then
    info=-7;return
   endif
   active=fluid==1
   call block_solid_faces()
  endif
  allocate(row(n+1),col(6*n),g(6*n),volume(n),bcdiag(n),rhs(n),precise_pressure(n))
  row(1)=0;bcdiag=0
  do k=1,nz
   do j=1,ny
    do i=1,nx
     c=index_of(i,j,k);loc=[i,j,k];h=[width(1,i),width(2,j),width(3,k)];volume(c)=product(h)
     if(.not.active(c))then
      rhs(c)=0;bcdiag(c)=1;row(c+1)=nnz;cycle
     endif
     net=volume(c)*divergence(i,j,k);rhs(c)=-rho*net/dt
     div_before=max(div_before,abs(net)/volume(c));net_before=net_before+net
     do a=1,3
      ! Form a shared face area from its tangential widths. Computing volume/h
      ! independently in adjacent cells can differ by one ulp on stretched y,
      ! breaking the exact coefficient symmetry required by preconditioned CG.
      area=h(modulo(a,3)+1)*h(modulo(a+1,3)+1)
      do s=-1,1,2
       other=loc;other(a)=loc(a)+s;side=2*(a-1)+1+(s+1)/2
       if(other(a)<1.or.other(a)>shape3(a))then
        if(periodic(a)==1)then
         other(a)=modulo(other(a)-1,shape3(a))+1
        else
         if(bc_kind(side)==1)then
          has_dirichlet=.true.;weight=area/(.5d0*h(a));nb=boundary_index(a,s,i,j,k)
          bcdiag(c)=bcdiag(c)+weight;rhs(c)=rhs(c)+weight*bc_value(nb)
         endif
         cycle
        endif
       endif
       neighbor=index_of(other(1),other(2),other(3))
       if(.not.active(neighbor))cycle
       weight=area/(.5d0*(h(a)+width(a,other(a))))
       nnz=nnz+1;col(nnz)=neighbor-1;g(nnz)=weight
      enddo
     enddo
     row(c+1)=nnz
    enddo
   enddo
  enddo
  if(present(fluid))then
   call anchor_components()
   if(info/=0)return
  else if(.not.has_dirichlet)then
   compat=sum(rhs);scale=max(sum(abs(rhs)),1d-30)
   if(abs(compat)>1d-10*scale)then
    info=-6;return
   endif
   rhs=rhs-compat*volume/sum(volume)
   bcdiag(1)=max(sum(g(row(1)+1:row(2))),1d0)
  endif
  if(periodic(2)==0.and.ny>1)then
   ! Resolve the strong wall-normal coupling in each preconditioner block.
   ! The pressure matrix, residual limits and velocity correction are unchanged.
   call pressure_yline_cg(nx,ny,nz,int(nnz,c_int),row,col(:nnz),g(:nnz),bcdiag+volume/1d300,rhs, &
       precise_pressure,tolerance,maxiter,iterations,linear_residual,info)
   pressure=real(precise_pressure,c_double)
  else
   ! Cyclic y lines retain the verified diagonal-preconditioned path.
   call thermal_be_flux(int(n,c_int),int(nnz,c_int),row,col(:nnz),g(:nnz),volume,bcdiag,rhs, &
       1d300,pressure,tolerance,maxiter,iterations,linear_residual,info)
   precise_pressure=pressure
  endif
  if(info/=0)return
  do k=1,nz
   do j=1,ny
    do i=2,nx
     if(.not.(active(index_of(i,j,k)).and.active(index_of(i-1,j,k))))cycle
     gradient=(precise_pressure(index_of(i,j,k))-precise_pressure(index_of(i-1,j,k)))/(.5d0*(width(1,i)+width(1,i-1)))
     vx(i,j,k)=vx(i,j,k)-dt/rho*gradient
    enddo
    if(periodic(1)==1.and.active(index_of(1,j,k)).and.active(index_of(shape3(1),j,k)))then
     gradient=(precise_pressure(index_of(1,j,k))-precise_pressure(index_of(shape3(1),j,k)))/(.5d0*(width(1,1)+width(1,shape3(1))))
     vx(1,j,k)=vx(1,j,k)-dt/rho*gradient;vx(nx+1,j,k)=vx(1,j,k)
    else if(periodic(1)==0)then
     if(bc_kind(1)==1.and.active(index_of(1,j,k)))vx(1,j,k)=vx(1,j,k)-dt/rho*(precise_pressure(index_of(1,j,k))-bc_value(boundary_index(1,-1,1,j,k)))/(.5d0*width(1,1))
     if(bc_kind(2)==1.and.active(index_of(shape3(1),j,k)))vx(nx+1,j,k)=vx(nx+1,j,k)-dt/rho*(bc_value(boundary_index(1,1,shape3(1),j,k))-precise_pressure(index_of(shape3(1),j,k)))/(.5d0*width(1,shape3(1)))
    endif
   enddo
  enddo
  do k=1,nz
   do i=1,nx
    do j=2,ny
     if(.not.(active(index_of(i,j,k)).and.active(index_of(i,j-1,k))))cycle
     gradient=(precise_pressure(index_of(i,j,k))-precise_pressure(index_of(i,j-1,k)))/(.5d0*(width(2,j)+width(2,j-1)))
     vy(i,j,k)=vy(i,j,k)-dt/rho*gradient
    enddo
    if(periodic(2)==1.and.active(index_of(i,1,k)).and.active(index_of(i,shape3(2),k)))then
     gradient=(precise_pressure(index_of(i,1,k))-precise_pressure(index_of(i,shape3(2),k)))/(.5d0*(width(2,1)+width(2,shape3(2))))
     vy(i,1,k)=vy(i,1,k)-dt/rho*gradient;vy(i,ny+1,k)=vy(i,1,k)
    else if(periodic(2)==0)then
     if(bc_kind(3)==1.and.active(index_of(i,1,k)))vy(i,1,k)=vy(i,1,k)-dt/rho*(precise_pressure(index_of(i,1,k))-bc_value(boundary_index(2,-1,i,1,k)))/(.5d0*width(2,1))
     if(bc_kind(4)==1.and.active(index_of(i,shape3(2),k)))vy(i,ny+1,k)=vy(i,ny+1,k)-dt/rho*(bc_value(boundary_index(2,1,i,shape3(2),k))-precise_pressure(index_of(i,shape3(2),k)))/(.5d0*width(2,shape3(2)))
    endif
   enddo
  enddo
  do j=1,ny
   do i=1,nx
    do k=2,nz
     if(.not.(active(index_of(i,j,k)).and.active(index_of(i,j,k-1))))cycle
     gradient=(precise_pressure(index_of(i,j,k))-precise_pressure(index_of(i,j,k-1)))/(.5d0*(width(3,k)+width(3,k-1)))
     vz(i,j,k)=vz(i,j,k)-dt/rho*gradient
    enddo
    if(periodic(3)==1.and.active(index_of(i,j,1)).and.active(index_of(i,j,shape3(3))))then
     gradient=(precise_pressure(index_of(i,j,1))-precise_pressure(index_of(i,j,shape3(3))))/(.5d0*(width(3,1)+width(3,shape3(3))))
     vz(i,j,1)=vz(i,j,1)-dt/rho*gradient;vz(i,j,nz+1)=vz(i,j,1)
    else if(periodic(3)==0)then
     if(bc_kind(5)==1.and.active(index_of(i,j,1)))vz(i,j,1)=vz(i,j,1)-dt/rho*(precise_pressure(index_of(i,j,1))-bc_value(boundary_index(3,-1,i,j,1)))/(.5d0*width(3,1))
     if(bc_kind(6)==1.and.active(index_of(i,j,shape3(3))))vz(i,j,nz+1)=vz(i,j,nz+1)-dt/rho*(bc_value(boundary_index(3,1,i,j,shape3(3)))-precise_pressure(index_of(i,j,shape3(3))))/(.5d0*width(3,shape3(3)))
    endif
   enddo
  enddo
  do k=1,nz
   do j=1,ny
    do i=1,nx
     if(.not.active(index_of(i,j,k)))cycle
     net=divergence(i,j,k);div_after=max(div_after,abs(net));net_after=net_after+net*volume(index_of(i,j,k))
    enddo
   enddo
  enddo
 contains
  subroutine block_solid_faces()
   integer::ix,jy,kz
   do kz=1,nz
    do jy=1,ny
     do ix=2,nx
      if(.not.(active(index_of(ix-1,jy,kz)).and.active(index_of(ix,jy,kz))))vx(ix,jy,kz)=0
     enddo
     if(.not.active(index_of(1,jy,kz)))vx(1,jy,kz)=0
     if(.not.active(index_of(shape3(1),jy,kz)))vx(nx+1,jy,kz)=0
     if(periodic(1)==1.and..not.(active(index_of(1,jy,kz)).and.active(index_of(shape3(1),jy,kz))))then
      vx(1,jy,kz)=0;vx(nx+1,jy,kz)=0
     endif
    enddo
   enddo
   do kz=1,nz
    do ix=1,nx
     do jy=2,ny
      if(.not.(active(index_of(ix,jy-1,kz)).and.active(index_of(ix,jy,kz))))vy(ix,jy,kz)=0
     enddo
     if(.not.active(index_of(ix,1,kz)))vy(ix,1,kz)=0
     if(.not.active(index_of(ix,shape3(2),kz)))vy(ix,ny+1,kz)=0
     if(periodic(2)==1.and..not.(active(index_of(ix,1,kz)).and.active(index_of(ix,shape3(2),kz))))then
      vy(ix,1,kz)=0;vy(ix,ny+1,kz)=0
     endif
    enddo
   enddo
   do jy=1,ny
    do ix=1,nx
     do kz=2,nz
      if(.not.(active(index_of(ix,jy,kz-1)).and.active(index_of(ix,jy,kz))))vz(ix,jy,kz)=0
     enddo
     if(.not.active(index_of(ix,jy,1)))vz(ix,jy,1)=0
     if(.not.active(index_of(ix,jy,shape3(3))))vz(ix,jy,nz+1)=0
     if(periodic(3)==1.and..not.(active(index_of(ix,jy,1)).and.active(index_of(ix,jy,shape3(3)))))then
      vz(ix,jy,1)=0;vz(ix,jy,nz+1)=0
     endif
    enddo
   enddo
  end subroutine

  subroutine anchor_components()
   ! Every disconnected all-Neumann fluid component needs its own compatibility
   ! check and gauge. Solids have identity rows and never connect fluid pockets.
   integer,allocatable::component(:),queue(:)
   integer::seed,head,tail,idx,edge,adjacent,m
   real(c_double)::component_sum,component_scale,component_volume
   logical::anchored
   allocate(component(n),queue(n));component=0
   do seed=1,n
    if(.not.active(seed).or.component(seed)/=0)cycle
    head=1;tail=1;queue(1)=seed;component(seed)=seed;anchored=.false.
    do while(head<=tail)
     idx=queue(head);head=head+1
     if(bcdiag(idx)>0)anchored=.true.
     do edge=row(idx)+1,row(idx+1)
      adjacent=col(edge)+1
      if(component(adjacent)==0)then
       tail=tail+1;queue(tail)=adjacent;component(adjacent)=seed
      endif
     enddo
    enddo
    if(anchored)cycle
    component_sum=sum(rhs(queue(:tail)));component_scale=max(sum(abs(rhs(queue(:tail)))),1d-30)
    if(abs(component_sum)>1d-10*component_scale)then
     info=-6;return
    endif
    component_volume=sum(volume(queue(:tail)))
    do m=1,tail
     idx=queue(m);rhs(idx)=rhs(idx)-component_sum*volume(idx)/component_volume
    enddo
    bcdiag(seed)=max(sum(g(row(seed)+1:row(seed+1))),1d0)
   enddo
  end subroutine

  integer function index_of(ix,iy,iz)result(c)
   integer,intent(in)::ix,iy,iz
   c=ix+nx*(iy-1+ny*(iz-1))
  end function
  real(c_double) function width(axis,index)result(h)
   integer,intent(in)::axis,index
   select case(axis)
    case(1);h=ex(index+1)-ex(index)
    case(2);h=ey(index+1)-ey(index)
    case(3);h=ez(index+1)-ez(index)
   end select
  end function
  integer function boundary_index(axis,side,ix,iy,iz)result(b)
   integer,intent(in)::axis,side,ix,iy,iz
   integer::offset
   offset=(side+1)/2
   select case(axis)
    case(1);b=offset*ny*nz+iy+ny*(iz-1)
    case(2);b=2*ny*nz+offset*nx*nz+ix+nx*(iz-1)
    case(3);b=2*(ny*nz+nx*nz)+offset*nx*ny+ix+nx*(iy-1)
   end select
  end function
  real(c_double) function divergence(ix,iy,iz)result(d)
   integer,intent(in)::ix,iy,iz
   d=(vx(ix+1,iy,iz)-vx(ix,iy,iz))/width(1,ix)+(vy(ix,iy+1,iz)-vy(ix,iy,iz))/width(2,iy) &
      +(vz(ix,iy,iz+1)-vz(ix,iy,iz))/width(3,iz)
  end function
 end subroutine

 ! SPD block-Jacobi preconditioner: exact tridiagonal solve along nonperiodic y.
 ! It includes the complete matrix diagonal and the two y-neighbour entries;
 ! x/z neighbours remain in the actual matrix-vector product. No flow symmetry
 ! is assumed, and all three-dimensional pressure modes are still solved.
 ! Extended working precision retains small pressure differences beside a large
 ! transient pressure correction. Evaluate gradients before rounding the output
 ! pressure to the public double-precision ABI. True residual limits are unchanged.
 subroutine pressure_yline_cg(nx,ny,nz,nnz,row,col,g,base,rhs,solution,tol,maxiter,iterations,relres,info)
  integer(c_int),intent(in)::nx,ny,nz,nnz,row(nx*ny*nz+1),col(nnz),maxiter
  real(c_double),intent(in)::g(nnz),base(nx*ny*nz),rhs(nx*ny*nz),tol
  real(pressure_work_kind),intent(out)::solution(nx*ny*nz)
  real(c_double),intent(out)::relres
  integer(c_int),intent(out)::iterations,info
  real(c_double),allocatable::lower(:),upper(:),pivot(:),res(:),z(:),direction(:),ap(:)
  real(pressure_work_kind),allocatable::precise_ap(:)
  real(c_double)::norm0,rz,newrz,den,alpha,beta
  integer(c_int)::n
  integer::i,j,k,c,e,neighbor
  n=nx*ny*nz;info=0;iterations=0;relres=0;solution=0
  allocate(lower(n),upper(n),pivot(n),res(n),z(n),direction(n),ap(n),precise_ap(n))
  lower=0;upper=0;pivot=base
  !$omp parallel do private(i,j,c,e,neighbor) if(n>4000)
  do k=1,nz
   do j=1,ny
    do i=1,nx
     c=i+nx*(j-1+ny*(k-1))
     do e=row(c)+1,row(c+1)
      neighbor=col(e)+1
      pivot(c)=pivot(c)+g(e)
      if(j>1.and.neighbor==c-nx)lower(c)=lower(c)-g(e)
      if(j<ny.and.neighbor==c+nx)upper(c)=upper(c)-g(e)
     enddo
    enddo
   enddo
  enddo
  ! Independent y lines: forward factorization, reused in every CG iteration.
  do k=1,nz
   do i=1,nx
    do j=1,ny
     c=i+nx*(j-1+ny*(k-1))
     if(j>1)then
      lower(c)=lower(c)/pivot(c-nx)
      pivot(c)=pivot(c)-lower(c)*upper(c-nx)
     endif
     if(pivot(c)<=0.or..not.ieee_is_finite(pivot(c)))then
      info=-20;return
     endif
    enddo
   enddo
  enddo
  res=rhs;norm0=sqrt(dot_product(res,res))
  if(norm0<1d-28)return
  call precondition(res,z)
  direction=z;rz=dot_product(res,z)
  do iterations=1,maxiter
   ! Fast double-precision search directions; high-precision accumulated
   ! solution and independently recomputed defects prevent cancellation drift.
   call multiply_flux(n,nnz,row,col,g,base,direction,ap)
   den=dot_product(direction,ap)
   if(den<=0.or..not.ieee_is_finite(den))then
    info=-4;return
   endif
   alpha=rz/den;solution=solution+alpha*direction;res=res-alpha*ap
   relres=sqrt(dot_product(res,res))/norm0
   if(relres<=tol)then
    call multiply_precise(solution,precise_ap)
    res=real(rhs-precise_ap,c_double);relres=sqrt(dot_product(res,res))/norm0
    if(relres<=max(20d0*tol,1d-11))exit
    call precondition(res,z)
    direction=z;rz=dot_product(res,z)
    cycle
   endif
   call precondition(res,z)
   newrz=dot_product(res,z);beta=newrz/rz;direction=z+beta*direction;rz=newrz
  enddo
  if(iterations>maxiter)then
   info=1;return
  endif
  call multiply_precise(solution,precise_ap)
  res=real(rhs-precise_ap,c_double);relres=sqrt(dot_product(res,res))/norm0
  if(relres>max(20d0*tol,1d-11))info=2
 contains
  subroutine multiply_precise(input,output)
   real(pressure_work_kind),intent(in)::input(n)
   real(pressure_work_kind),intent(out)::output(n)
   integer::idx,edge
   !$omp parallel do private(edge) if(n>4000)
   do idx=1,n
    output(idx)=base(idx)*input(idx)
    do edge=row(idx)+1,row(idx+1)
     output(idx)=output(idx)+g(edge)*(input(idx)-input(col(edge)+1))
    enddo
   enddo
  end subroutine
  subroutine precondition(input,output)
   real(c_double),intent(in)::input(n)
   real(c_double),intent(out)::output(n)
   integer::ix,jy,kz,idx
   !$omp parallel do collapse(2) private(jy,idx) if(n>4000)
   do kz=1,nz
    do ix=1,nx
     idx=ix+nx*ny*(kz-1);output(idx)=input(idx)
     do jy=2,ny
      idx=ix+nx*(jy-1+ny*(kz-1))
      output(idx)=input(idx)-lower(idx)*output(idx-nx)
     enddo
     output(idx)=output(idx)/pivot(idx)
     do jy=ny-1,1,-1
      idx=ix+nx*(jy-1+ny*(kz-1))
      output(idx)=(output(idx)-upper(idx)*output(idx+nx))/pivot(idx)
     enddo
    enddo
   enddo
  end subroutine
 end subroutine
end module
