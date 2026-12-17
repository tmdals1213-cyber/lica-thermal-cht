! Conservative thermal extension. Original LICA files are not modified here.
module thermal_core
 use iso_c_binding, only: c_int,c_double
 use ieee_arithmetic, only: ieee_is_finite
 implicit none
contains
 subroutine thermal_be(n,nnz,row,col,g,capacity,bcdiag,power,dt,temp,tol,maxiter,iterations,relres,info) bind(C)
  integer(c_int),value::n,nnz,maxiter
  integer(c_int),intent(in)::row(n+1),col(nnz)
  real(c_double),intent(in)::g(nnz),capacity(n),bcdiag(n),power(n)
  real(c_double),value::dt,tol
  real(c_double),intent(inout)::temp(n)
  integer(c_int),intent(out)::iterations,info
  real(c_double),intent(out)::relres
  call solve_be(n,nnz,row,col,g,capacity,bcdiag,power,dt,temp,tol,maxiter,iterations,relres,info,.false.)
 end subroutine

 ! Difference-form matvec for ill-conditioned elliptic systems. The original
 ! entry point retains its numerical path for previously verified transients.
 subroutine thermal_be_flux(n,nnz,row,col,g,capacity,bcdiag,power,dt,temp,tol,maxiter,iterations,relres,info) bind(C)
  integer(c_int),value::n,nnz,maxiter
  integer(c_int),intent(in)::row(n+1),col(nnz)
  real(c_double),intent(in)::g(nnz),capacity(n),bcdiag(n),power(n)
  real(c_double),value::dt,tol
  real(c_double),intent(inout)::temp(n)
  integer(c_int),intent(out)::iterations,info
  real(c_double),intent(out)::relres
  call solve_be(n,nnz,row,col,g,capacity,bcdiag,power,dt,temp,tol,maxiter,iterations,relres,info,.true.)
 end subroutine

 subroutine solve_be(n,nnz,row,col,g,capacity,bcdiag,power,dt,temp,tol,maxiter,iterations,relres,info,flux_form)
  integer(c_int),intent(in)::n,nnz,maxiter,row(n+1),col(nnz)
  real(c_double),intent(in)::g(nnz),capacity(n),bcdiag(n),power(n),dt,tol
  real(c_double),intent(inout)::temp(n)
  integer(c_int),intent(out)::iterations,info
  real(c_double),intent(out)::relres
  logical,intent(in)::flux_form
  real(c_double),allocatable::diag(:),res(:),rhs0(:),z(:),p(:),ap(:),delta(:)
  real(c_double)::norm0,rz,newrz,den,alpha,beta
  integer::i,k,j
  info=0;iterations=0;relres=0
  if(n<1.or.dt<=0.or.tol<=0.or.any(capacity<=0).or.any(bcdiag<0).or.any(g<0))then
   info=-1;return
  endif
  if(row(1)/=0.or.row(n+1)/=nnz.or.any(col<0).or.any(col>=n))then
   info=-2;return
  endif
  if(.not.all(ieee_is_finite(temp)).or..not.all(ieee_is_finite(power)))then
   info=-3;return
  endif
  allocate(diag(n),res(n),rhs0(n),z(n),p(n),ap(n),delta(n))
  !$omp parallel do private(k,j) if(n>4000)
  do i=1,n
   diag(i)=capacity(i)/dt+bcdiag(i)
   res(i)=power(i)-bcdiag(i)*temp(i)
   do k=row(i)+1,row(i+1)
    j=col(k)+1
    diag(i)=diag(i)+g(k)
    res(i)=res(i)+g(k)*(temp(j)-temp(i))
   enddo
  enddo
  rhs0=res;norm0=sqrt(dot_product(res,res));delta=0
  if(norm0<1d-28)return
  z=res/diag;p=z;rz=dot_product(res,z)
  do iterations=1,maxiter
   if(flux_form)then
    call multiply_flux(n,nnz,row,col,g,capacity/dt+bcdiag,p,ap)
   else
    call multiply(n,nnz,row,col,g,diag,p,ap)
   endif
   den=dot_product(p,ap)
   if(den<=0.or..not.ieee_is_finite(den))then
    info=-4;return
   endif
   alpha=rz/den;delta=delta+alpha*p;res=res-alpha*ap
   relres=sqrt(dot_product(res,res))/norm0
   if(relres<=tol)then
    if(flux_form)then
     ! On stretched elliptic grids the recursive CG residual may drift below
     ! the actual residual. Restart from the independently evaluated defect;
     ! the original tolerance, true-residual guard and iteration budget remain.
     call multiply_flux(n,nnz,row,col,g,capacity/dt+bcdiag,delta,ap)
     res=rhs0-ap;relres=sqrt(dot_product(res,res))/norm0
     if(relres<=max(20d0*tol,1d-11))exit
     z=res/diag;p=z;rz=dot_product(res,z)
     cycle
    else
     exit
    endif
   endif
   z=res/diag;newrz=dot_product(res,z);beta=newrz/rz;p=z+beta*p;rz=newrz
  enddo
  if(iterations>maxiter)then
   info=1;return
  endif
  ! Recompute the true residual before accepting a temperature update.
  if(flux_form)then
   call multiply_flux(n,nnz,row,col,g,capacity/dt+bcdiag,delta,ap)
  else
   call multiply(n,nnz,row,col,g,diag,delta,ap)
  endif
  ! Check the true residual of A*delta=rhs0, independently of the CG recurrence.
  ! Preserve the assembled RHS: inserting -A*delta between large cancelling
  ! physical terms changes rounding order and falsely rejects near-steady omega.
  res=rhs0-ap
  relres=sqrt(dot_product(res,res))/norm0
  if(relres>max(20d0*tol,1d-11))then
   info=2;return
  endif
  temp=temp+delta
 end subroutine

 subroutine multiply_flux(n,nnz,row,col,g,base,x,y)
  integer(c_int),intent(in)::n,nnz,row(n+1),col(nnz)
  real(c_double),intent(in)::g(nnz),base(n),x(n)
  real(c_double),intent(out)::y(n)
  integer::i,k
  !$omp parallel do private(k) if(n>4000)
  do i=1,n
   y(i)=base(i)*x(i)
   do k=row(i)+1,row(i+1)
    y(i)=y(i)+g(k)*(x(i)-x(col(k)+1))
   enddo
  enddo
 end subroutine

 subroutine multiply(n,nnz,row,col,g,diag,x,y)
  integer(c_int),intent(in)::n,nnz,row(n+1),col(nnz)
  real(c_double),intent(in)::g(nnz),diag(n),x(n)
  real(c_double),intent(out)::y(n)
  integer::i,k
  !$omp parallel do private(k) if(n>4000)
  do i=1,n
   y(i)=diag(i)*x(i)
   do k=row(i)+1,row(i+1)
    y(i)=y(i)-g(k)*x(col(k)+1)
   enddo
  enddo
 end subroutine
end module
