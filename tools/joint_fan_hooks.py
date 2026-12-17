"""Add guarded prepare/apply APIs for simultaneous native IBM and cut mass.

The pressure-free physical momentum predictor and actual GFI targets are
reused. Only the pressure/IBM correction is solved together externally. The
native code independently audits the imported faces before any commit.
"""
from build_native_solid import replace_once


def joint_state(s):
    start=s.index(' subroutine fan_density_trial(')
    stop=s.index('  call fan_cut_dump_constraints()',start)+len('  call fan_cut_dump_constraints()')
    prepare=s[start:stop]
    prepare=prepare.replace('subroutine fan_density_trial(target_si,diagnostics,info)',
                            'subroutine fan_joint_prepare(target_si,info)')
    prepare=prepare.replace('real(c_double),intent(out)::diagnostics(12)', 'real(c_double)::diagnostics(12)')
    prepare=replace_once(prepare,'  info=0;diagnostics=0;target=', '''  if(.not.cut_mode.or.cut_joint_ready)then
   info=-20;return
  endif
  ! The joint saddle solve supplies TOTAL physical pressure. Do not apply the
  ! old fictitious-domain Neumann pressure reconstruction to this cut-domain
  ! operator: it is not its paired gradient and accumulates spurious pressure.
  cut_joint_mode=.true.;pressure_guess=0;have_pressure_base=.false.
  info=0;diagnostics=0;target=''')
    prepare+='''
  pq=0;FCVAVG=0
  cut_joint_ready=.true.
 end subroutine
'''
    begin=prepare.index('  if(.not.have_pressure_base)then')
    end=prepare.index('  U=free_u;V=free_v;W=free_w',begin)
    prepare=prepare[:begin]+'''  base_pressure=0;pressure_gradient=0
  ! Keep only the prescribed ambient-pressure contribution at openings. The
  ! homogeneous-boundary joint multiplier supplies the interior pressure.
  P=0
  P(0,1:N2M,1:N3M)=2d0*left_pb
  P(N1,1:N2M,1:N3M)=2d0*right_pb
'''+prepare[end:]
    # Reuse the independent native mass, velocity and GFI audit, including the
    # already guarded final-backflow density check. It does not alter forcing.
    start=s.index('  diagnostics=0\n  do k=',stop)
    stop=s.index('\n end subroutine',start)
    audit=s[start:stop]
    audit=replace_once(audit,'  diagnostics=0','''  diagnostics=0
  if(.not.have_iterate)trial_pressure=1d99/(density_reference_si*reference_speed**2)''')
    # Geometry fractions, rather than signed-distance centre classification,
    # identify all actual cut fluid cells for the pressure diagnostics.
    audit=audit.replace('mask=center_phi>1d-10','mask=cut_new>0').replace('mask=center_phi<=1d-10','mask=cut_new==0')
    apply='''
 subroutine fan_joint_apply(us,vs,ws,pc_si,diagnostics,info) bind(C)
  real(c_double),intent(in)::us(N1,N2M,N3M),vs(N1M,N2,N3M),ws(N1M,N2M,N3),pc_si(N1M,N2M,N3M)
  real(c_double),intent(out)::diagnostics(12)
  integer(c_int),intent(out)::info
  real(c_double)::scale,residual,h(3)
  integer::i,j,k
  info=0;diagnostics=0
  if(.not.cut_joint_ready.or..not.density_pending.or..not.cut_ready)then
   info=-20;return
  endif
  if(.not.all(ieee_is_finite(us)).or..not.all(ieee_is_finite(vs)).or..not.all(ieee_is_finite(ws)).or..not.all(ieee_is_finite(pc_si)))then
   info=-21;return
  endif
  U(1:N1,1:N2M,1:N3M)=us/reference_speed
  V(1:N1M,1:N2,1:N3M)=vs/reference_speed
  W(1:N1M,1:N2M,1:N3)=ws/reference_speed
  P(1:N1M,1:N2M,1:N3M)=base_pressure(1:N1M,1:N2M,1:N3M)+pc_si/(density_reference_si*reference_speed**2)
  ! Report nonlinear CHANGE in total pressure separately from the full
  ! physical correction (which the caller records in its joint-solve audit).
  trial_pressure=0
  if(have_iterate)trial_pressure(1:N1M,1:N2M,1:N3M)=P(1:N1M,1:N2M,1:N3M)-cut_joint_previous_p
  if(.not.allocated(cut_joint_previous_p))allocate(cut_joint_previous_p(N1M,N2M,N3M))
  cut_joint_previous_p=P(1:N1M,1:N2M,1:N3M)
  call AMBIENT_GHOSTS()
  pq=0
'''+audit+'''
  cut_joint_ready=.false.
  if(diagnostics(1)>1d-5.or.max(diagnostics(9),diagnostics(10))>1d-6)info=-22
 end subroutine
'''
    s=replace_once(s,' logical::cut_dump_enabled=.false.', ''' logical::cut_dump_enabled=.false.,cut_joint_mode=.false.,cut_joint_ready=.false.
 real(c_double),allocatable::cut_joint_previous_p(:,:,:)''')
    s=s.replace('if(.not.cut_mode.or.have_iterate)return',
                'if(.not.cut_mode.or.(have_iterate.and..not.cut_joint_mode))return')
    s=replace_once(s,"  inquire(file='dump_cut_constraints.in',exist=cut_dump_enabled)",
                   "  inquire(file='dump_cut_constraints.in',exist=cut_dump_enabled)\n  if(cut_joint_mode)cut_dump_enabled=.true.")
    s=s.replace('if(.not.cut_mode.or.have_iterate.or..not.cut_dump_enabled)return',
                'if(.not.cut_mode.or.(have_iterate.and..not.cut_joint_mode).or..not.cut_dump_enabled)return')
    s=replace_once(s,"  if(cut_mode)then\n   if(.not.cut_ready.or.last_residual(1)>1d-5", "  if(cut_joint_ready)error stop 'Joint candidate not applied before commit'\n  if(cut_joint_mode.and.max(last_residual(9),last_residual(10))>1d-6)error stop 'Joint IBM mismatch before commit'\n  if(cut_mode)then\n   if(.not.cut_ready.or.last_residual(1)>1d-5")
    return replace_once(s,'end module',prepare+apply+'\nend module')
