! Rectilinear periodic-x/z, impermeable-y pressure correction for verification.
! Uses the same staggered divergence and centre distances as original UCALC.
! Not a replacement for generic inlet/outlet/IBM pressure boundary treatment.
module channel_pressure
 use iso_c_binding
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,M1,M2,M3,X,Y,Z,IPX,IPZ,IBMON,DTCONST,PHCAP
 use mod_flowarray,only:U,V,W
 use thermal_core,only:thermal_be
 implicit none
 private
 public::channel_pressure_solve,channel_projection_test
 integer(c_int),allocatable,save::row(:),col(:)
 real(c_double),allocatable,save::g(:),volume(:),gauge(:),rhs(:),solution(:)
 integer(c_int),save::nc,nnz
contains
 subroutine initialize()
  integer::i,j,k,n,a,s,loc(3),neighbor(3),shape3(3),other
  real(c_double)::h(3),area
  if(IPX/=1.or.IPZ/=1.or.IBMON/=0)error stop 'Channel projection requires periodic x/z without IBM'
  nc=N1M*N2M*N3M;nnz=0;shape3=[N1M,N2M,N3M]
  allocate(row(nc+1),col(6*nc),g(6*nc),volume(nc),gauge(nc),rhs(nc),solution(nc));gauge=0;row(1)=0
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=index_of(i,j,k);loc=[i,j,k];h=[X(i+1)-X(i),Y(j+1)-Y(j),Z(k+1)-Z(k)]
     volume(n)=product(h)
     do a=1,3
      area=volume(n)/h(a)
      do s=-1,1,2
       neighbor=loc;neighbor(a)=loc(a)+s
       if(a==2.and.(neighbor(a)<1.or.neighbor(a)>shape3(a)))cycle
       neighbor(a)=modulo(neighbor(a)-1,shape3(a))+1;other=index_of(neighbor(1),neighbor(2),neighbor(3))
       nnz=nnz+1;col(nnz)=other-1;g(nnz)=area/(.5d0*(h(a)+width(a,neighbor(a))))
      enddo
     enddo
     row(n+1)=nnz
    enddo
   enddo
  enddo
  gauge(1)=sum(g(row(1)+1:row(2)))
 end subroutine

 subroutine channel_pressure_solve(phi)
  real(c_double),intent(out)::phi(0:M1,0:M2,0:M3)
  integer::i,j,k,n
  integer(c_int)::info,iterations
  real(c_double)::div,compatibility,scale,relative
  if(.not.allocated(row))call initialize()
  if(DTCONST<=0)error stop 'Nonpositive projection substep'
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     n=index_of(i,j,k)
     div=(U(i+1,j,k)-U(i,j,k))/(X(i+1)-X(i)) &
        +(V(i,j+1,k)-V(i,j,k))/(Y(j+1)-Y(j))+(W(i,j,k+1)-W(i,j,k))/(Z(k+1)-Z(k))
     rhs(n)=-div*volume(n)/DTCONST
    enddo
   enddo
  enddo
  ! Avoid expensive Poisson iterations for divergence already at roundoff.
  ! This is 1000 times stricter than the post-projection acceptance budget.
  if(maxval(abs(rhs)/volume)*DTCONST<1d-12)then
   phi=0d0;return
  endif
  compatibility=sum(rhs);scale=max(sum(abs(rhs)),1d-25)
  if(abs(compatibility)>1d-9*scale)error stop 'Pressure RHS violates global flux compatibility'
  rhs=rhs-compatibility*volume/sum(volume)
  solution=0
  ! A positive pressure gauge removes the constant nullspace. With dt=1e300
  ! the capacity/dt contribution is numerically negligible: this is Poisson,
  ! not physical pressure diffusion or an artificial-compressibility evolution.
  call thermal_be(nc,nnz,row,col(:nnz),g(:nnz),volume,gauge,rhs,1d300,solution,1d-10, &
      20000_c_int,iterations,relative,info)
  if(info/=0)then
   write(*,*)'Channel pressure rejection',info,relative,iterations
   error stop 'Pressure correction failed'
  endif
  phi=0
  do k=1,N3M
   do j=1,N2M
    do i=1,N1M
     phi(i,j,k)=solution(index_of(i,j,k))
    enddo
   enddo
  enddo
  phi(0,:,:)=phi(N1M,:,:);phi(N1,:,:)=phi(1,:,:)
  phi(:,:,0)=phi(:,:,N3M);phi(:,:,N3)=phi(:,:,1)
  phi(:,0,:)=phi(:,1,:);phi(:,N2,:)=phi(:,N2M,:)
 end subroutine

 subroutine channel_projection_test()
  real(c_double),allocatable::exact(:,:,:),phi(:,:,:)
  real(c_double)::pi,xx,yy,zz,error,pressure_error
  integer::i,j,k,im,km,unit
  allocate(exact(0:M1,0:M2,0:M3),phi(0:M1,0:M2,0:M3));exact=0;pi=acos(-1d0)
  do k=1,N3M
   zz=.5d0*(Z(k)+Z(k+1))-Z(1)
   do j=1,N2M
    yy=.5d0*(Y(j)+Y(j+1))-Y(1)
    do i=1,N1M
     xx=.5d0*(X(i)+X(i+1))-X(1)
     exact(i,j,k)=cos(2*pi*xx/(X(N1)-X(1)))*cos(pi*yy/(Y(N2)-Y(1)))*cos(2*pi*zz/(Z(N3)-Z(1)))
    enddo
   enddo
  enddo
  U=0;V=0;W=0;DTCONST=.1d0;PHCAP=0
  do k=1,N3M
   km=modulo(k-2,int(N3M))+1
   do j=1,N2M
    do i=1,N1M
     im=modulo(i-2,int(N1M))+1
     U(i,j,k)=1d0+DTCONST*(exact(i,j,k)-exact(im,j,k))/(.5d0*(width(1,i)+width(1,im)))
     if(j>1)V(i,j,k)=DTCONST*(exact(i,j,k)-exact(i,j-1,k))/(.5d0*(width(2,j)+width(2,j-1)))
     W(i,j,k)=DTCONST*(exact(i,j,k)-exact(i,j,km))/(.5d0*(width(3,k)+width(3,km)))
    enddo
   enddo
  enddo
  call AMBIENT_PREDICT;call channel_pressure_solve(phi);call UCALC(phi)
  error=max(maxval(abs(U(1:N1M,1:N2M,1:N3M)-1d0)),maxval(abs(V(1:N1M,1:N2,1:N3M))),maxval(abs(W(1:N1M,1:N2M,1:N3))))
  pressure_error=maxval(abs(phi(1:N1M,1:N2M,1:N3M)-(exact(1:N1M,1:N2M,1:N3M)-exact(1,1,1))))
  open(newunit=unit,file='projection_test.dat',status='replace');write(unit,*)error,pressure_error;close(unit)
  if(error>1d-8.or.pressure_error>1d-8)error stop 'Manufactured projection test failed'
  U=0;V=0;W=0
 end subroutine

 integer function index_of(i,j,k)result(n)
  integer,intent(in)::i,j,k
  n=i+N1M*(j-1+N2M*(k-1))
 end function
 real(c_double) function width(a,i)result(h)
  integer,intent(in)::a,i
  select case(a)
   case(1);h=X(i+1)-X(i)
   case(2);h=Y(i+1)-Y(i)
   case(3);h=Z(i+1)-Z(i)
  end select
 end function
end module
