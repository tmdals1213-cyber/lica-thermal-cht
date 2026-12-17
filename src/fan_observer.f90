! Dimensional observations of actual moving-IBM flow; no imposed mass flow.
module fan_observer
 use mod_common,only:N1,N2,N3,N1M,N2M,N3M,X,Y,Z,XMP,YMP,ZMP,TIME,DT,NTIME
 use mod_flowarray,only:U,V,W,P,TNU
 use mod_rotor_motion,only:reference_speed,reference_time,physical_diameter,omega_now,angle_now, &
     component_functions,axis_x_mm,length_mm
 use ieee_arithmetic,only:ieee_is_finite
 implicit none
 real*8,allocatable::su(:,:,:),sv(:,:,:),sw(:,:,:),sp(:,:,:),sn(:,:,:)
 real*8::sample_start,weight=0d0,rho,previous_time=0d0
 integer::history,output_interval
contains
 subroutine fan_observe_initialize()
  integer::unit,dims(3)
  logical::exists
  character(8)::magic
  real*8::saved_time
  open(newunit=unit,file='observer.in',status='old');read(unit,*)sample_start,rho,output_interval;close(unit)
  allocate(su(N1,N2M,N3M),sv(N1M,N2,N3M),sw(N1M,N2M,N3),sp(N1M,N2M,N3M),sn(N1M,N2M,N3M))
  su=0;sv=0;sw=0;sp=0;sn=0;weight=0;previous_time=TIME*reference_time
  inquire(file='fan_average_restart.bin',exist=exists)
  if(exists)then
   open(newunit=unit,file='fan_average_restart.bin',access='stream',form='unformatted',status='old')
   read(unit)magic,dims,saved_time,weight
   if(magic/='FANSUM01'.or.any(dims/=[N1M,N2M,N3M]).or.abs(saved_time-previous_time)>1d-10) &
      error stop 'Fan averaging restart differs from native flow time/grid'
   read(unit)su,sv,sw,sp,sn;close(unit)
  elseif(previous_time>1d-12)then
   error stop 'Native restart requires matching fan averaging state'
  endif
  open(newunit=history,file='fan_history.csv',status='replace')
  write(history,'(A)')'step,time_s,rpm,angle_rad,Q_inlet_m3_s,Q_outlet_m3_s,p_inlet_Pa,p_outlet_Pa,sample_time_s'
 end subroutine

 subroutine fan_observe_step()
  integer::j,k,i,unit
  real*8::now,dtw,qin,qout,pin,pout,ai,ao,area,fs,fr,fh,scale
  now=TIME*reference_time;dtw=max(0d0,now-max(previous_time,sample_start));previous_time=now
  if(.not.all(ieee_is_finite(U)).or..not.all(ieee_is_finite(P)))error stop 'Nonfinite fan flow'
  su=su+dtw*U(1:N1,1:N2M,1:N3M)*reference_speed
  sv=sv+dtw*V(1:N1M,1:N2,1:N3M)*reference_speed
  sw=sw+dtw*W(1:N1M,1:N2M,1:N3)*reference_speed
  sp=sp+dtw*P(1:N1M,1:N2M,1:N3M)*rho*reference_speed**2
  sn=sn+dtw*TNU(1:N1M,1:N2M,1:N3M)*physical_diameter*reference_speed;weight=weight+dtw
  qin=0;qout=0;pin=0;pout=0;ai=0;ao=0
  do k=1,N3M
   do j=1,N2M
    area=(Y(j+1)-Y(j))*(Z(k+1)-Z(k))*physical_diameter**2
    call component_functions(X(1),YMP(j),ZMP(k),fs,fr,fh)
    if(fs>0)then
     qin=qin+U(1,j,k)*reference_speed*area;pin=pin+P(1,j,k)*area;ai=ai+area
    endif
    call component_functions(X(N1),YMP(j),ZMP(k),fs,fr,fh)
    if(fs>0)then
     qout=qout+U(N1,j,k)*reference_speed*area;pout=pout+P(N1M,j,k)*area;ao=ao+area
    endif
   enddo
  enddo
  scale=rho*reference_speed**2
  write(history,'(I0,8(",",ES24.15))')NTIME,now,omega_now/reference_time*60d0/(2d0*acos(-1d0)),angle_now, &
        qin,qout,pin/max(ai,1d-30)*scale,pout/max(ao,1d-30)*scale,weight
  flush(history)
  if(mod(NTIME,output_interval)==0)call fan_observe_save()
 end subroutine

 subroutine fan_observe_save()
  integer::unit
  open(newunit=unit,file='fan_average_restart.bin',access='stream',form='unformatted',status='replace')
  write(unit)'FANSUM01',[N1M,N2M,N3M],previous_time,weight
  write(unit)su,sv,sw,sp,sn;close(unit)
 end subroutine

 subroutine fan_observe_finalize()
  call fan_observe_save();close(history)
 end subroutine
end module
