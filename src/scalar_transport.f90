! Conservative rectilinear scalar transport for the RANS extension.
! Explicit upwind advection; backward Euler diffusion and nonnegative destruction.
! SI face velocities, scalar diffusivity and volumetric source.
! Optional whole-cell mask and internal wall Dirichlet data support SST walls.
module scalar_transport
 use iso_c_binding
 use ieee_arithmetic,only:ieee_is_finite
 use thermal_core,only:thermal_be
 implicit none
contains
 ! Original ABI: six constant side values. Retained for existing native callers.
 subroutine fv_scalar_step(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff, &
    vx,vy,vz,diffusivity,source,loss,dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6)
  real(c_double),intent(in)::bc_value(6),bc_diff(6)
  real(c_double),intent(in)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(in)::diffusivity(nx*ny*nz),source(nx*ny*nz),loss(nx*ny*nz)
  real(c_double),value::dt,tolerance
  real(c_double),intent(inout)::field(nx*ny*nz)
  real(c_double),intent(out)::dt_limit,flux_defect,linear_residual
  integer(c_int),intent(out)::iterations,info
  real(c_double),allocatable::values(:),diffs(:)
  integer::counts(6),start,side,total
  if(min(nx,ny,nz)<1)then
   info=-1;iterations=0;dt_limit=0;flux_defect=0;linear_residual=0;return
  endif
  counts=[ny*nz,ny*nz,nx*nz,nx*nz,nx*ny,nx*ny];total=sum(counts)
  allocate(values(total),diffs(total));start=1
  do side=1,6
   values(start:start+counts(side)-1)=bc_value(side)
   diffs(start:start+counts(side)-1)=bc_diff(side);start=start+counts(side)
  enddo
  call fv_scalar_step_profiles(nx,ny,nz,ex,ey,ez,periodic,bc_kind,values,diffs, &
      vx,vy,vz,diffusivity,source,loss,dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info)
 end subroutine

 ! Packed boundary planes: xmin(y,z), xmax(y,z), ymin(x,z), ymax(x,z),
 ! zmin(x,y), zmax(x,y), each in Fortran order. Storage scales with surface area.
 subroutine fv_scalar_step_profiles(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff, &
    vx,vy,vz,diffusivity,source,loss,dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny)),bc_diff(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),intent(in)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(in)::diffusivity(nx*ny*nz),source(nx*ny*nz),loss(nx*ny*nz)
  real(c_double),value::dt,tolerance
  real(c_double),intent(inout)::field(nx*ny*nz)
  real(c_double),intent(out)::dt_limit,flux_defect,linear_residual
  integer(c_int),intent(out)::iterations,info
  call scalar_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff,vx,vy,vz,diffusivity,source,loss, &
      dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info)
 end subroutine

 subroutine fv_scalar_step_masked(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff, &
    vx,vy,vz,diffusivity,source,loss,dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info, &
    fluid,wall_value,wall_diff) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6),fluid(nx*ny*nz)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny)),bc_diff(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),intent(in)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(in)::diffusivity(nx*ny*nz),source(nx*ny*nz),loss(nx*ny*nz),wall_value(6,nx*ny*nz),wall_diff(nx*ny*nz)
  real(c_double),value::dt,tolerance
  real(c_double),intent(inout)::field(nx*ny*nz)
  real(c_double),intent(out)::dt_limit,flux_defect,linear_residual
  integer(c_int),intent(out)::iterations,info
  call scalar_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff,vx,vy,vz,diffusivity,source,loss, &
      dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info,fluid,wall_value,wall_diff)
 end subroutine

 ! Density-weighted scalar: face inputs are mass flux densities [kg/m2/s],
 ! diffusivity/wall_diff are rho*D and source is rho*S. Loss remains [1/s].
 subroutine fv_density_scalar_step(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff, &
    vx,vy,vz,diffusivity,source,loss,dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info, &
    fluid,wall_value,wall_diff,density,density_old) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6),fluid(nx*ny*nz)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny)),bc_diff(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),intent(in)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(in)::diffusivity(nx*ny*nz),source(nx*ny*nz),loss(nx*ny*nz),wall_value(6,nx*ny*nz),wall_diff(nx*ny*nz)
  real(c_double),intent(in)::density(nx*ny*nz),density_old(nx*ny*nz)
  real(c_double),value::dt,tolerance
  real(c_double),intent(inout)::field(nx*ny*nz)
  real(c_double),intent(out)::dt_limit,flux_defect,linear_residual
  integer(c_int),intent(out)::iterations,info
  call scalar_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff,vx,vy,vz,diffusivity,source,loss, &
      dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info,fluid,wall_value,wall_diff,density,density_old)
 end subroutine

 subroutine scalar_grid(nx,ny,nz,ex,ey,ez,periodic,bc_kind,bc_value,bc_diff, &
    vx,vy,vz,diffusivity,source,loss,dt,field,tolerance,maxiter,dt_limit,flux_defect,linear_residual,iterations,info,fluid,wall_value,wall_diff,density,density_old)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1)
  integer(c_int),intent(in)::periodic(3),bc_kind(6)
  real(c_double),intent(in)::bc_value(2*(ny*nz+nx*nz+nx*ny)),bc_diff(2*(ny*nz+nx*nz+nx*ny))
  real(c_double),intent(in)::vx(nx+1,ny,nz),vy(nx,ny+1,nz),vz(nx,ny,nz+1)
  real(c_double),intent(in)::diffusivity(nx*ny*nz),source(nx*ny*nz),loss(nx*ny*nz)
  real(c_double),value::dt,tolerance
  real(c_double),intent(inout)::field(nx*ny*nz)
  real(c_double),intent(out)::dt_limit,flux_defect,linear_residual
  integer(c_int),intent(out)::iterations,info
  integer(c_int),intent(in),optional::fluid(nx*ny*nz)
  real(c_double),intent(in),optional::wall_value(6,nx*ny*nz),wall_diff(nx*ny*nz)
  real(c_double),intent(in),optional::density(nx*ny*nz),density_old(nx*ny*nz)
  integer(c_int),allocatable::row(:),col(:)
  real(c_double),allocatable::weights(:),capacity(:),bcdiag(:),power(:),outgoing(:),divergence(:),through(:)
  integer::n,c,i,j,k,a,s,nface,bface,nnz,neighbor,loc(3),nloc(3),shape3(3)
  real(c_double)::h(3),hn,area,q,conductance,scale,speedscale,vol
  info=0;iterations=0;dt_limit=huge(1d0);flux_defect=0;linear_residual=0
  n=nx*ny*nz;shape3=[nx,ny,nz]
  if(present(density))then
   if(.not.present(density_old))then
    info=-12;return
   endif
   if(any(density<=0).or.any(density_old<=0).or..not.all(ieee_is_finite(density)).or..not.all(ieee_is_finite(density_old)))then
    info=-12;return
   endif
  endif
  if(min(nx,ny,nz)<1.or.dt<=0.or.tolerance<=0.or.maxiter<1)then
   info=-1;return
  endif
  if(any(ex(2:)<=ex(:nx)).or.any(ey(2:)<=ey(:ny)).or.any(ez(2:)<=ez(:nz)))then
   info=-2;return
  endif
  if(any(periodic<0).or.any(periodic>1).or.any(bc_kind<0).or.any(bc_kind>1))then
   info=-3;return
  endif
  if(any(diffusivity<=0).or.any(loss<0).or.any(bc_diff<0))then
   info=-4;return
  endif
  if(.not.all(ieee_is_finite(ex)).or..not.all(ieee_is_finite(ey)).or..not.all(ieee_is_finite(ez)).or. &
    .not.all(ieee_is_finite(field)).or..not.all(ieee_is_finite(diffusivity)).or. &
    .not.all(ieee_is_finite(source)).or..not.all(ieee_is_finite(loss)).or. &
    .not.all(ieee_is_finite(vx)).or..not.all(ieee_is_finite(vy)).or..not.all(ieee_is_finite(vz)).or. &
    .not.all(ieee_is_finite(bc_value)).or..not.all(ieee_is_finite(bc_diff)).or. &
    .not.ieee_is_finite(dt).or..not.ieee_is_finite(tolerance))then
   info=-5;return
  endif
  if(present(fluid))then
   if(.not.present(wall_value).or..not.present(wall_diff))then
    info=-10;return
   endif
   if(any(fluid<0).or.any(fluid>1).or..not.any(fluid==1).or.any(wall_diff<0).or. &
       .not.all(ieee_is_finite(wall_value)).or..not.all(ieee_is_finite(wall_diff)))then
    info=-10;return
   endif
  endif
  speedscale=max(maxval(abs(vx)),maxval(abs(vy)),maxval(abs(vz)),1d-30)
  if(periodic(1)==1)then
   if(maxval(abs(vx(1,:,:)-vx(nx+1,:,:)))>1d-12*speedscale)then
    info=-6;return
   endif
  endif
  if(periodic(2)==1)then
   if(maxval(abs(vy(:,1,:)-vy(:,ny+1,:)))>1d-12*speedscale)then
    info=-6;return
   endif
  endif
  if(periodic(3)==1)then
   if(maxval(abs(vz(:,:,1)-vz(:,:,nz+1)))>1d-12*speedscale)then
    info=-6;return
   endif
  endif
  allocate(row(n+1),col(6*n),weights(6*n),capacity(n),bcdiag(n),power(n),outgoing(n),divergence(n),through(n))
  nnz=0;row(1)=0;outgoing=0;divergence=0;through=0
  do k=1,nz
   do j=1,ny
    do i=1,nx
     c=index_of(i,j,k);loc=[i,j,k];h=[ex(i+1)-ex(i),ey(j+1)-ey(j),ez(k+1)-ez(k)]
     capacity(c)=product(h);bcdiag(c)=loss(c)*capacity(c);power(c)=source(c)*capacity(c)
     vol=product(h)
     if(present(density))then
      capacity(c)=density(c)*vol;bcdiag(c)=loss(c)*capacity(c)
      divergence(c)=(density(c)-density_old(c))*vol/dt
     endif
     if(present(fluid))then
      if(fluid(c)==0)then
       bcdiag(c)=0;power(c)=0;divergence(c)=0;row(c+1)=nnz;cycle
      endif
     endif
     do a=1,3
      area=vol/h(a)
      do s=-1,1,2
       nloc=loc;nloc(a)=loc(a)+s;nface=2*(a-1)+1
       if(s==1)nface=nface+1
       q=face_speed(a,s,i,j,k)*s*area
       outgoing(c)=outgoing(c)+max(q,0d0);divergence(c)=divergence(c)+q;through(c)=through(c)+abs(q)
       if(nloc(a)<1.or.nloc(a)>shape3(a))then
        if(periodic(a)==1)then
         nloc(a)=modulo(nloc(a)-1,shape3(a))+1
        else
         bface=boundary_index(a,s,i,j,k)
         if(bc_kind(nface)==1)then
          conductance=bc_diff(bface)*area/(.5d0*h(a))
          bcdiag(c)=bcdiag(c)+conductance;power(c)=power(c)+conductance*bc_value(bface)
         elseif(q<0)then
          info=-7;return
         endif
         power(c)=power(c)-q*merge(field(c),bc_value(bface),q>=0)
         cycle
        endif
       endif
       neighbor=index_of(nloc(1),nloc(2),nloc(3));hn=cell_width(a,nloc(a))
       if(present(fluid))then
        if(fluid(neighbor)==0)then
         if(abs(face_speed(a,s,i,j,k))>1d-12*speedscale)then
          info=-11;return
         endif
         conductance=wall_diff(c)*area/(.5d0*h(a))
         bcdiag(c)=bcdiag(c)+conductance;power(c)=power(c)+conductance*wall_value(nface,c)
         cycle
        endif
       endif
       conductance=area/(.5d0*h(a)/diffusivity(c)+.5d0*hn/diffusivity(neighbor))
       nnz=nnz+1;col(nnz)=neighbor-1;weights(nnz)=conductance
       power(c)=power(c)-q*merge(field(c),field(neighbor),q>=0)
      enddo
     enddo
     row(c+1)=nnz
    enddo
   enddo
  enddo
  scale=max(maxval(through),1d-30);flux_defect=maxval(abs(divergence))/scale
  if(flux_defect>1d-8)then
   info=-8;return
  endif
  do c=1,n
   vol=capacity(c)
   if(present(density))vol=capacity(c)*density_old(c)/density(c)
   if(outgoing(c)>0)dt_limit=min(dt_limit,vol/outgoing(c))
  enddo
  if(dt>dt_limit*(1d0+1d-12))then
   info=-9;return
  endif
  if(present(density))then
   if(present(fluid))then
    where(fluid==1)field=field*density_old/density
   else
    field=field*density_old/density
   endif
  endif
  call thermal_be(int(n,c_int),int(nnz,c_int),row,col(:nnz),weights(:nnz),capacity,bcdiag,power, &
      dt,field,tolerance,maxiter,iterations,linear_residual,info)
 contains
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
  integer function index_of(ix,iy,iz)result(c)
   integer,intent(in)::ix,iy,iz
   c=ix+nx*(iy-1+ny*(iz-1))
  end function
  real(c_double) function cell_width(axis,index)result(width)
   integer,intent(in)::axis,index
   select case(axis)
    case(1);width=ex(index+1)-ex(index)
    case(2);width=ey(index+1)-ey(index)
    case(3);width=ez(index+1)-ez(index)
   end select
  end function
  real(c_double) function face_speed(axis,side,ix,iy,iz)result(speed)
   integer,intent(in)::axis,side,ix,iy,iz
   integer::offset
   offset=(side+1)/2
   select case(axis)
    case(1);speed=vx(ix+offset,iy,iz)
    case(2);speed=vy(ix,iy+offset,iz)
    case(3);speed=vz(ix,iy,iz+offset)
   end select
  end function
 end subroutine
end module
