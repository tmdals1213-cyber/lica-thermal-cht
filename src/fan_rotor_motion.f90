! Analytic demonstration geometry for the original LICA moving-IBM driver.
! Original geometry package is unchanged. Millimetre coordinates are retained
! at the existing rotor-wall repair interface; all user inputs are explicit.
module mod_rotor_motion
 use iso_fortran_env,only:real64
 implicit none
 real(real64),save::rotor_re,physical_diameter,rpm,kinematic_nu,inflow_ratio,ramp_time
 real(real64),save::reference_speed,reference_time,omega_max,omega_now=0d0,angle_now=0d0
 real(real64),save::ctheta=1d0,stheta=0d0,x_half,length_mm,motion_scale=1d0
 real(real64),parameter::axis_x_mm=-62.86d0
 real(real64)::casing_r,hub_r,tip_r,blade_chord,blade_thickness,pitch,rotor_half
 real(real64),allocatable::box_lo(:,:),box_hi(:,:)
 integer::blade_count,box_count
contains
 subroutine load_rotor(filename)
  character(*),intent(in)::filename
  integer::unit,b
  real(real64)::ramp_s,pitch_deg
  open(newunit=unit,file=filename,status='old')
  read(unit,*)physical_diameter,rpm,kinematic_nu,inflow_ratio,ramp_s
  read(unit,*)x_half;close(unit)
  if(physical_diameter<=0.or.abs(rpm)<1d-12.or.kinematic_nu<=0.or.ramp_s<=0.or.inflow_ratio/=0) &
      error stop 'Explicit positive scales, nonzero RPM and quiescent pressure-driven start required'
  reference_speed=abs(rpm)*acos(-1d0)*physical_diameter/60d0
  reference_time=physical_diameter/reference_speed;rotor_re=physical_diameter*reference_speed/kinematic_nu
  length_mm=physical_diameter*1000d0;omega_max=sign(2d0,rpm);ramp_time=ramp_s/reference_time
  open(newunit=unit,file='fan_geometry.in',status='old')
  read(unit,*)casing_r,hub_r,tip_r,blade_chord,blade_thickness,pitch_deg,blade_count,rotor_half
  read(unit,*)box_count;allocate(box_lo(3,box_count),box_hi(3,box_count))
  do b=1,box_count
   read(unit,*)box_lo(:,b),box_hi(:,b)
  enddo
  close(unit);pitch=pitch_deg*acos(-1d0)/180d0
  if(hub_r<=0.or.tip_r<=hub_r.or.casing_r<=tip_r.or.blade_count<1)error stop 'Invalid fan dimensions'
 end subroutine

 subroutine update_rotor(t)
  real(real64),intent(in)::t
  real(real64)::s,pi
  pi=acos(-1d0);s=max(0d0,t)
  if(s<ramp_time)then
   omega_now=omega_max*.5d0*(1d0-cos(pi*s/ramp_time))
   angle_now=omega_max*.5d0*(s-ramp_time/pi*sin(pi*s/ramp_time))
  else
   omega_now=omega_max;angle_now=omega_max*(s-.5d0*ramp_time)
  endif
  ctheta=cos(angle_now);stheta=sin(angle_now)
 end subroutine

 real(real64) function box_sdf(q,half)result(f)
  real(real64),intent(in)::q(3),half(3)
  real(real64)::d(3)
  d=abs(q)-half;f=sqrt(sum(max(d,0d0)**2))+min(maxval(d),0d0)
 end function

 subroutine component_functions(x,y,z,fs,fr,fh)
  real(real64),intent(in)::x,y,z
  real(real64),intent(out)::fs,fr,fh
  real(real64)::q(3),xx,yy,zz,yr,zr,r,a,rad,tan,chord,normal,d(2)
  integer::b
  xx=x*length_mm+axis_x_mm;yy=y*length_mm;zz=z*length_mm;r=sqrt(yy*yy+zz*zz)
  fs=casing_r-r;q=[xx,yy,zz]
  do b=1,box_count
   fs=min(fs,box_sdf(q-.5d0*(box_lo(:,b)+box_hi(:,b)),.5d0*(box_hi(:,b)-box_lo(:,b))))
  enddo
  yr=ctheta*yy+stheta*zz;zr=-stheta*yy+ctheta*zz
  fr=huge(1d0)
  do b=0,blade_count-1
   a=2d0*acos(-1d0)*b/blade_count
   rad=yr*cos(a)+zr*sin(a);tan=-yr*sin(a)+zr*cos(a)
   chord=tan*cos(pitch)+x*length_mm*sin(pitch)
   normal=x*length_mm*cos(pitch)-tan*sin(pitch)
   fr=min(fr,box_sdf([rad-.5d0*(hub_r+tip_r),chord,normal], &
                      [.5d0*(tip_r-hub_r),.5d0*blade_chord,.5d0*blade_thickness]))
  enddo
  d=[abs(x*length_mm)-rotor_half,r-hub_r]
  fh=sqrt(sum(max(d,0d0)**2))+min(maxval(d),0d0)
  fs=fs/length_mm;fr=fr/length_mm;fh=fh/length_mm
 end subroutine

 real(real64) function rotor_sdf(x,y,z)result(f)
  real(real64),intent(in)::x,y,z
  real(real64)::fs,fr,fh
  call component_functions(x,y,z,fs,fr,fh);f=min(fs,fr,fh)
 end function

 logical function rotating_owner(x,y,z)result(moving)
  real(real64),intent(in)::x,y,z
  real(real64)::fs,fr,fh
  call component_functions(x,y,z,fs,fr,fh)
  moving=min(fr,fh)<fs
  if(fs<=1d-10.and.min(fr,fh)<=1d-10)moving=.false.
 end function
end module
