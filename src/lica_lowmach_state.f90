! Steady low-Mach material state for an isolated original-LICA build.
! Fixed thermodynamic pressure is applied by the outer EOS/energy iteration.
! Inner pseudo-time iterations keep density fixed; they are not physical time.
module lica_lowmach_state
 use iso_c_binding
 use ieee_arithmetic,only:ieee_is_finite
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,X,Y,Z,REI
 use mod_flowarray,only:U,V,W,TNU
 implicit none
 real(c_double),allocatable::lm_rho(:),lm_nu(:),lm_rx(:,:,:),lm_ry(:,:,:),lm_rz(:,:,:)
 real(c_double)::lm_reference_density,lm_mu
contains
 subroutine lm_initialize(nu,rho)
  real(c_double),intent(in)::nu,rho
  integer::unit,i,j,k,n
  allocate(lm_rho(N1M*N2M*N3M),lm_nu(N1M*N2M*N3M))
  open(newunit=unit,file='density.dat',status='old')
  do n=1,size(lm_rho)
   read(unit,*)lm_rho(n)
  enddo
  close(unit)
  if(any(lm_rho<=0).or..not.all(ieee_is_finite(lm_rho)))error stop 'Invalid low-Mach density'
  lm_reference_density=rho;lm_mu=rho*nu;lm_nu=lm_mu/lm_rho
  allocate(lm_rx(N1,N2M,N3M),lm_ry(N1M,N2,N3M),lm_rz(N1M,N2M,N3))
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
 end subroutine

 real(c_double) function lm_cell(i,j,k)result(rho)
  integer,intent(in)::i,j,k
  integer::ii,jj,kk
  ii=max(1,min(N1M,i));jj=max(1,min(N2M,j));kk=modulo(k-1,N3M)+1
  rho=lm_rho(ii+N1M*(jj-1+N2M*(kk-1)))
 end function

 real(c_double) function lm_face(c,i,j,k)result(rho)
  integer,intent(in)::c,i,j,k
  select case(c)
  case(1)
   rho=.5d0*(lm_cell(i-1,j,k)+lm_cell(i,j,k))
   if(i<=1)rho=lm_reference_density ! prescribed reservoir temperature/density
  case(2);rho=.5d0*(lm_cell(i,j-1,k)+lm_cell(i,j,k))
  case(3);rho=.5d0*(lm_cell(i,j,k-1)+lm_cell(i,j,k))
  end select
 end function

 real(c_double) function lm_phi(i,j,k)result(phi)
  integer,intent(in)::i,j,k
  integer::kk
  real(c_double)::divu
  kk=modulo(k-1,N3M)+1
  divu=(U(i+1,j,kk)-U(i,j,kk))/(X(i+1)-X(i)) &
      +(V(i,j+1,kk)-V(i,j,kk))/(Y(j+1)-Y(j)) &
      +(W(i,j,kk+1)-W(i,j,kk))/(Z(kk+1)-Z(kk))
  ! Original laminar Laplacian needs +mu/3 grad(div u); deviatoric eddy
  ! stress needs -2/3 grad(mu_t div u). TNU is mu_t/rho_ref/(L*Uref).
  phi=(REI/3d0-2d0*TNU(i,j,kk)/3d0)*divu
 end function

 real(c_double) function lm_dilation(c,i,j,k)result(value)
  integer,intent(in)::c,i,j,k
  integer::km
  value=0
  select case(c)
  case(1)
   if(i>1)value=(lm_phi(i,j,k)-lm_phi(i-1,j,k))/(.5d0*(X(i+1)-X(i-1)))
  case(2)
   if(j>1)value=(lm_phi(i,j,k)-lm_phi(i,j-1,k))/(.5d0*(Y(j+1)-Y(j-1)))
  case(3)
   km=modulo(k-2,N3M)+1
   value=(lm_phi(i,j,k)-lm_phi(i,j,km))/(.5d0*(Z(k+1)-Z(k)+Z(km+1)-Z(km)))
  end select
 end function
end module
