! Pressure-opening predictor for the incremental LICA projection.
! The adjacent interior predictor already contains -dt*grad(p_old). Undo that
! term before extrapolation, then apply the OLD pressure gradient at the actual
! open face. Copying U(2) directly loses the boundary-to-interior pressure jump
! and permits a nearly arbitrary pressure offset in an otherwise stagnant duct.
! AMBIENT_GHOSTS supplies p_ghost = 2*p_ambient_or_kinetic - p_interior.
! PHI still has homogeneous Dirichlet data in AMBIENT_PROJECT. Ambient kinetic
! pressure is lagged over each RK substage, as in the original boundary routine.
! This first duct case has CLOSED lateral boundaries (OPENX=0).
subroutine ambient_predict
 use mod_common
 use mod_poiss_mgbicg,only:OPENX
 use mod_flowarray,only:U,V,W,P
 implicit none
 if(any(abs(OPENX(1:N1M))>1d-14))error stop 'Fan duct predictor requires closed lateral boundaries'
 U(1,1:N2M,1:N3M)=U(2,1:N2M,1:N3M)+DTCONST* &
   ((P(2,1:N2M,1:N3M)-P(1,1:N2M,1:N3M))*VVDX(2) &
    -(P(1,1:N2M,1:N3M)-P(0,1:N2M,1:N3M))*SSDX(1))
 U(N1,1:N2M,1:N3M)=U(N1M,1:N2M,1:N3M)+DTCONST* &
   ((P(N1M,1:N2M,1:N3M)-P(N1M-1,1:N2M,1:N3M))*VVDX(N1M) &
    -(P(N1,1:N2M,1:N3M)-P(N1M,1:N2M,1:N3M))*SSDX(N1M))
 call ambient_blocked_normals
end subroutine
