! Geometric VOF: one linear liquid plane in the *open* part of each Cartesian
! cell.  The eight signed nodal values use the same 6 tetrahedra and corner
! order (z fastest) as GyroidCut. Each column is independent and local.
module lica_plic3d
  use iso_c_binding
  implicit none
  integer, parameter :: dp=c_double
  integer, parameter :: tet(4,6)=reshape([1,5,7,8, 1,5,6,8, 1,3,7,8, &
                                         1,3,4,8, 1,2,6,8, 1,2,4,8],[4,6])
  type simplex
     real(dp) :: x(3,4),vol
  end type
contains
  pure subroutine partition(s,p,n)
    real(dp),intent(in) :: s(4)
    integer,intent(out) :: p(4),n
    integer :: i,j
    n=0; j=5
    do i=1,4
       if (s(i)>0) then
          n=n+1; p(n)=i
       else
          j=j-1; p(j)=i
       end if
    end do
  end subroutine

  pure real(dp) function tet_fraction(s) result(f)
    ! Positive portion of a tetrahedron. Exact for a linear signed field.
    real(dp),intent(in) :: s(4)
    real(dp) :: a,b,c,d,u,v,w,z
    integer :: p(4),n
    if (minval(s)>=0) then
       f=1; return
    else if (maxval(s)<=0) then
       f=0; return
    end if
    call partition(s,p,n)
    a=s(p(1)); b=s(p(2)); c=s(p(3)); d=s(p(4))
    select case(n)
    case(1)
       f=(a/(a-b))*(a/(a-c))*(a/(a-d))
    case(2)
       u=a/(a-c); v=a/(a-d); w=b/(b-c); z=b/(b-d)
       f=u*v+z*(u*(1-v)+w*(1-u))
    case default
       f=1-(d/(d-a))*(d/(d-b))*(d/(d-c))
    end select
  end function

  pure subroutine trim_tet(t,s,bits,k)
    ! Triangulate t intersected with s>0 into at most three simplexes.
    type(simplex), intent(in) :: t
    real(dp),intent(in) :: s(4)
    type(simplex),intent(out) :: bits(3)
    integer,intent(out) :: k
    integer :: p(4),n
    real(dp) :: a(3),b(3),c(3),d(3),e(3),f(3),g(3),h(3),u,v,w,z
    if (maxval(s)<=0) then
       k=0; return
    else if (minval(s)>=0) then
       bits(1)=t; k=1; return
    end if
    call partition(s,p,n)
    a=t%x(:,p(1)); b=t%x(:,p(2)); c=t%x(:,p(3)); d=t%x(:,p(4))
    select case(n)
    case(1)
       k=1
       u=s(p(1))/(s(p(1))-s(p(2))); v=s(p(1))/(s(p(1))-s(p(3))); w=s(p(1))/(s(p(1))-s(p(4)))
       bits(1)%x=reshape([a,a+u*(b-a),a+v*(c-a),a+w*(d-a)],[3,4])
       bits(1)%vol=t%vol*u*v*w
    case(2)
       k=3
       u=s(p(1))/(s(p(1))-s(p(3))); v=s(p(1))/(s(p(1))-s(p(4)))
       w=s(p(2))/(s(p(2))-s(p(3))); z=s(p(2))/(s(p(2))-s(p(4)))
       e=a+u*(c-a); f=a+v*(d-a); g=b+w*(c-b); h=b+z*(d-b)
       bits(1)%x=reshape([a,b,e,f],[3,4]); bits(1)%vol=t%vol*u*v
       bits(2)%x=reshape([b,e,f,h],[3,4]); bits(2)%vol=t%vol*u*(1-v)*z
       bits(3)%x=reshape([b,e,g,h],[3,4]); bits(3)%vol=t%vol*(1-u)*w*z
    case default
       k=3
       u=s(p(1))/(s(p(1))-s(p(4))); v=s(p(2))/(s(p(2))-s(p(4))); w=s(p(3))/(s(p(3))-s(p(4)))
       e=a+u*(d-a); f=b+v*(d-b); g=c+w*(d-c)
       bits(1)%x=reshape([a,b,c,e],[3,4]); bits(1)%vol=t%vol*u
       bits(2)%x=reshape([b,c,e,f],[3,4]); bits(2)%vol=t%vol*(1-u)*v
       bits(3)%x=reshape([c,e,f,g],[3,4]); bits(3)%vol=t%vol*(1-u)*(1-v)*w
    end select
  end subroutine

  pure real(dp) function slab_fraction(s) result(f)
    ! When a thin strip leaves three vertices just inside the plane,
    ! 1 - volume(outside) loses all significant digits. Accumulate
    ! the positive tetrahedra in the same order as trim_tet instead.
    real(dp), intent(in) :: s(4)
    integer :: i
    real(dp) :: d,u,remaining
    d=minval(s)
    if (d<0 .and. count(s>0)==3) then
       f=0; remaining=1
       do i=1,4
          if (s(i)<=0) cycle
          u=s(i)/(s(i)-d)
          f=f+remaining*u
          remaining=remaining*(1._dp-u)
       end do
    else
       f=tet_fraction(s)
    end if
  end function

  pure real(dp) function plane_offset(coords,weights,n,requested,steps,relative) result(d)
    ! Invert volume(d) in the actually open polyhedron. No container-wide
    ! bisection is needed when a fluid sliver occupies only a small interval.
    integer,intent(in) :: n,steps
    logical,intent(in) :: relative
    real(dp),intent(in) :: coords(4,18),weights(18),requested
    real(dp) :: lo,hi,amount
    integer :: m,k
    lo=minval(coords(:,1:n)); hi=maxval(coords(:,1:n))
    do k=1,steps
       d=.5_dp*(hi+lo); amount=0
       if (relative) then
          do m=1,n
             amount=amount+weights(m)*slab_fraction(d-coords(:,m))
          end do
       else
          do m=1,n
             amount=amount+weights(m)*tet_fraction(d-coords(:,m))
          end do
       end if
       if (amount<requested) then
          lo=d
       else
          hi=d
       end if
    end do
    d=.5_dp*(hi+lo)
  end function

  ! Uniform-box CDF via antiderivative of the two-shortest-axes CDF.
  ! Folding at the midpoint avoids cancellation for negative normals.
  pure real(dp) function primitive(x,a,b) result(v)
    real(dp),intent(in):: x,a,b
    if (x<=0) then
       v=0
    else if (x>=a+b) then
       v=x-.5_dp*(a+b)
    else if (x<a) then
       v=x*x*x/(6*a*b)
    else if (x<=b) then
       v=((x-.5_dp*a)**2+a*a/12)/(2*b)
    else
       v=x-.5_dp*(a+b)+(a+b-x)**3/(6*a*b)
    end if
  end function

  pure real(dp) function box_fraction(m,d) result(v)
    real(dp),intent(in) :: m(3),d
    real(dp) :: a,b,c,x,y,t
    a=abs(m(1)); b=abs(m(2)); c=abs(m(3))
    if (a>b) then
       t=a; a=b; b=t
    end if
    if (b>c) then
       t=b; b=c; c=t
    end if
    if (a>b) then
       t=a; a=b; b=t
    end if
    x=d-sum(min(0._dp,m)); t=a+b+c
    if (x<=0) then
       v=0
    else if (x>=t) then
       v=1
    else
       y=min(x,t-x)
       v=(primitive(y,a,b)-primitive(y-c,a,b))/c
       if (x>t*.5_dp) v=1-v
    end if
  end function

  pure subroutine one(normal,level,alpha,swept,axis,out,relative)
    ! swept(1:2) = nonnegative fractions of open donor volume exiting
    ! the low/high face; output(1:2) = corresponding liquid volumes
    ! divided by the open donor volume. out(3:5) = eps, d, rebuilt Y.
    real(dp),intent(in) :: normal(3),level(8),alpha,swept(2)
    integer,intent(in) :: axis
    logical,intent(in) :: relative
    real(dp),intent(out) :: out(5)
    type(simplex) :: unit,fluid(18),bits(3)
    real(dp) :: xyz(3,8),m(3),d,lo,hi,thick,s(4),tot,dirs(4,18),plane(4,18),weights(18)
    real(dp) :: requested,recovered,origin
    integer :: i,j,k,n,side,nb,steps
    out=0
    if (minval(level)>=0.and.maxval(level)>0) then
       lo=sum(min(0._dp,normal)); hi=sum(max(0._dp,normal))
       do i=1,47
          d=(lo+hi)*.5_dp
          if (box_fraction(normal,d)<alpha) then
             lo=d
          else
             hi=d
          end if
       end do
       d=(lo+hi)*.5_dp; out(3:5)=[1._dp,d,box_fraction(normal,d)]
       do side=1,2
          thick=swept(side)
          if (thick<=0) cycle
          m=normal; m(axis)=normal(axis)*thick
          out(side)=thick*box_fraction(m,d-merge(0._dp,(1-thick)*normal(axis),side==1))
       end do
       return
    end if
    do i=0,7
       xyz(:,i+1)=real([i/4,mod(i/2,2),mod(i,2)],dp)
    end do
    n=0; unit%vol=1._dp/6
    do j=1,6
       unit%x=xyz(:,tet(:,j))
       call trim_tet(unit,level(tet(:,j)),bits,nb)
       do k=1,nb
          if (bits(k)%vol<=0) cycle
          n=n+1; fluid(n)=bits(k); weights(n)=bits(k)%vol
          plane(:,n)=matmul(normal,fluid(n)%x)
       end do
    end do
    if (n==0) return
    tot=sum(weights(1:n))
    d=plane_offset(plane,weights,n,alpha*tot,47,.false.)
    out(3:4)=[tot,d]
    do j=1,n
       out(5)=out(5)+weights(j)*tet_fraction(d-plane(:,j))/tot
    end do
    do side=1,2
       if (swept(side)<=0) cycle
       do j=1,n
          dirs(:,j)=fluid(j)%x(axis,:)
          if (side==2) dirs(:,j)=1._dp-dirs(:,j)
       end do
       steps=47
       requested=swept(side)*tot
       if (relative) then
          ! Resolve the slab from its own end of the open interval.
          ! Relative accuracy matters when the receiver is a tiny corner.
          origin=minval(dirs(:,1:n))
          dirs(:,1:n)=dirs(:,1:n)-origin
          steps=47+max(0,1-exponent(swept(side)))
       end if
       thick=plane_offset(dirs,weights,n,requested,steps,relative)
       recovered=0
       do j=1,n
          s=thick-dirs(:,j)
          call trim_tet(fluid(j),s,bits,nb)
          do k=1,nb
             out(side)=out(side)+bits(k)%vol*tet_fraction(d-matmul(normal,bits(k)%x))/tot
             if (relative) recovered=recovered+bits(k)%vol
          end do
       end do
       if (relative) then
          ! Never use normalization to rescue a geometrically incorrect slab.
          if (recovered<=0 .or. abs(recovered-requested)>2.e-10_dp*requested) then
             out(side)=-1._dp
          else
             out(side)=out(side)*(requested/recovered)
          end if
       end if
    end do
  end subroutine

  subroutine plic_sweeps(n,axis,workers,normals,levels,alphas,swept,out) bind(C,name='plic_sweeps')
    integer(c_int),value::n,axis,workers
    real(c_double),intent(in)::normals(3,n),levels(8,n),alphas(n),swept(2,n)
    real(c_double),intent(out)::out(5,n)
    integer::i
    !$omp parallel do if(n>=256.and.workers>1) num_threads(workers) schedule(static) default(shared) private(i)
    do i=1,n
       call one(normals(:,i),levels(:,i),alphas(i),swept(:,i),axis,out(:,i),.false.)
    end do
    !$omp end parallel do
  end subroutine

  subroutine plic_relative(n,axis,workers,normals,levels,alphas,swept,out) bind(C,name='plic_relative')
    integer(c_int),value::n,axis,workers
    real(c_double),intent(in)::normals(3,n),levels(8,n),alphas(n),swept(2,n)
    real(c_double),intent(out)::out(5,n)
    integer::i
    !$omp parallel do if(n>=256.and.workers>1) num_threads(workers) schedule(static) default(shared) private(i)
    do i=1,n
       call one(normals(:,i),levels(:,i),alphas(i),swept(:,i),axis,out(:,i),.true.)
    end do
    !$omp end parallel do
  end subroutine
end module
