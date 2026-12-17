! SST-2003m local closure, SI units. This module does NOT solve k/omega transport.
! Equations/variant: https://tmbwg.github.io/turbmodels/sst.html
! Production is limited in BOTH equations; use strain, not vorticity.
module sst2003m_core
 use iso_c_binding
 use, intrinsic::ieee_arithmetic,only:ieee_is_finite
 implicit none
 private
 public::sst2003m_evaluate
 real(c_double),parameter::bstar=.09d0,a1=.31d0,sw2=.856d0
contains
 subroutine sst2003m_evaluate(n,rho,nu,tke,omega,distance,grad_u,gradk_dot_gradw,prt,output,info) bind(C)
  integer(c_int),value,intent(in)::n
  real(c_double),intent(in)::rho(n),nu(n),tke(n),omega(n),distance(n)
  real(c_double),intent(in)::grad_u(3,3,n),gradk_dot_gradw(n),prt(n)
  ! Rows: nu_t,F1,F2,sigma_k,sigma_omega,beta,gamma,P_k,P_omega,
  !       D_k,D_omega,cross_omega,alpha_t,S.
  real(c_double),intent(out)::output(14,n)
  integer(c_int),intent(out)::info
  integer::c,i,j
  real(c_double)::s2,s,f1,f2,cdkw,arg1,arg2,denom,nut,beta,gamma,pk,po,ratio
  info=0;output=0d0
  if(n<=0)then
   info=-1;return
  endif
  do c=1,n
   if(.not.all(ieee_is_finite([rho(c),nu(c),tke(c),omega(c),distance(c), &
      gradk_dot_gradw(c),prt(c)])) .or. .not.all(ieee_is_finite(grad_u(:,:,c))))then
    info=c;return
   endif
   if(min(rho(c),nu(c),omega(c),distance(c),prt(c))<=0d0 .or. tke(c)<0d0)then
    info=c;return
   endif
  enddo
  !$omp parallel do private(i,j,s2,s,f1,f2,cdkw,arg1,arg2,denom,nut,beta,gamma,pk,po,ratio)
  do c=1,n
   s2=0d0
   do j=1,3
    do i=1,3
     s2=s2+.5d0*(grad_u(i,j,c)+grad_u(j,i,c))**2
    enddo
   enddo
   s=sqrt(s2)
   cdkw=max(2d0*rho(c)*sw2*gradk_dot_gradw(c)/omega(c),1d-10)
   arg1=min(max(sqrt(tke(c))/(bstar*omega(c)*distance(c)), &
       500d0*nu(c)/(distance(c)**2*omega(c))),4d0*rho(c)*sw2*tke(c)/(cdkw*distance(c)**2))
   arg2=max(2d0*sqrt(tke(c))/(bstar*omega(c)*distance(c)),500d0*nu(c)/(distance(c)**2*omega(c)))
   ! tanh has rounded to one long before these caps; avoid exponent overflow.
   f1=tanh(min(arg1,10d0)**4);f2=tanh(min(arg2,30d0)**2)
   denom=max(a1*omega(c),s*f2)
   nut=a1*tke(c)/denom
   beta=f1*.075d0+(1d0-f1)*.0828d0
   gamma=f1*(5d0/9d0)+(1d0-f1)*.44d0
   pk=min(nut*s2,10d0*bstar*tke(c)*omega(c))
   ! Algebraic Pk/nu_t removes 0/0 at k=0 using the k->0+ limit.
   ratio=min(s2,10d0*bstar*omega(c)*denom/a1)
   po=gamma*ratio
   output(:,c)=[nut,f1,f2,f1*.85d0+(1d0-f1),f1*.5d0+(1d0-f1)*sw2,beta,gamma, &
      pk,po,bstar*tke(c)*omega(c),beta*omega(c)**2, &
      2d0*(1d0-f1)*sw2*gradk_dot_gradw(c)/omega(c),nut/prt(c),s]
  enddo
  !$omp end parallel do
  do c=1,n
   if(.not.all(ieee_is_finite(output(:,c))))then
    info=c;return
   endif
  enddo
 end subroutine
end module
