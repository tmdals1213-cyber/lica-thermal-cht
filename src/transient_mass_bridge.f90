! Physical-time low-Mach continuity component. Face arguments are mass flux
! densities [kg/m2/s], mass_rate = (rho_new-rho_old)/dt [kg/m3/s].
! Returns a pressure correction [Pa] and corrects m by -dt grad(phi).
! Does not by itself advance momentum, energy or moving geometry.
module transient_mass_bridge
 use iso_c_binding
 use pressure_projection,only:project_grid
 implicit none
contains
 subroutine project_transient_mass(nx,ny,nz,ex,ey,ez,periodic,kind,bc,dt, &
    mx,my,mz,pressure,tolerance,maxiter,linear,before,after,net_before,net_after,iterations,info,fluid,mass_rate) bind(C)
  integer(c_int),value::nx,ny,nz,maxiter
  real(c_double),intent(in)::ex(nx+1),ey(ny+1),ez(nz+1),bc(2*(ny*nz+nx*nz+nx*ny)),mass_rate(nx*ny*nz)
  integer(c_int),intent(in)::periodic(3),kind(6),fluid(nx*ny*nz)
  real(c_double),value::dt,tolerance
  real(c_double),intent(inout)::mx(nx+1,ny,nz),my(nx,ny+1,nz),mz(nx,ny,nz+1)
  real(c_double),intent(out)::pressure(nx*ny*nz),linear,before,after,net_before,net_after
  integer(c_int),intent(out)::iterations,info
  call project_grid(nx,ny,nz,ex,ey,ez,periodic,kind,bc,dt,1d0,mx,my,mz,pressure,tolerance,maxiter, &
     linear,before,after,net_before,net_after,iterations,info,fluid,mass_rate)
 end subroutine
end module
