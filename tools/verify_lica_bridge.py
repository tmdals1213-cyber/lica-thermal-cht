"""Test real LICA array modules + native thermal hook, with prescribed test flow.

This is an integration/ABI test. It does NOT solve Navier-Stokes.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',OMP_DYNAMIC='FALSE')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.model import build,benchmark_velocity,advection
from lica_thermal.runner import engine,export_lica_bundle,atomic_json
from build_lica import FLAGS


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['PATH']=str(Path(args.compiler).parent)+os.pathsep+env.get('PATH','')
    s=json.loads((ROOT/'cases/channel_heating.json').read_text());m=build(s);export_lica_bundle(m,output/'thermal_model.bin',.02,.1)
    stub='''module mod_rotor_motion
 implicit none
 real*8::omega_now=0d0,reference_time=.1d0,physical_diameter=.02d0
contains
 real*8 function rotor_sdf(x,y,z)result(phi)
 real*8,intent(in)::x,y,z
 phi=y-.001d0/physical_diameter
 end function
end module
'''
    harness='''program bridge_test
 use mod_common
 use mod_flowarray
 use lica_thermal_bridge,only:lica_thermal_initialize,lica_thermal_advance,lica_thermal_finalize
 implicit none
 integer::i,j,k
 N1M=40;N2M=16;N3M=4;N1=N1M+1;N2=N2M+1;N3=N3M+1;ILES=0;TIME=0d0;NTIME=0
 do i=1,N1
 X(i)=real(i-1,8)/real(N1M,8)
 enddo
 do j=1,N2
 Y(j)=real(j-1,8)/real(N2M,8)*.2d0
 enddo
 do k=1,N3
 Z(k)=real(k-1,8)/real(N3M,8)*.1d0
 enddo
 XMP(1:N1M)=.5d0*(X(1:N1M)+X(2:N1))
 YMP(1:N2M)=.5d0*(Y(1:N2M)+Y(2:N2))
 ZMP(1:N3M)=.5d0*(Z(1:N3M)+Z(2:N3))
 allocate(U(0:N1,0:N2,0:N3),V(0:N1,0:N2,0:N3),W(0:N1,0:N2,0:N3))
 U=0;V=0;W=0
 do j=1,N2M
 if(YMP(j)>.05d0)U(1:N1,j,1:N3M)=.1d0
 enddo
 call lica_thermal_initialize()
 DT=.1d0
 do NTIME=1,100
 call lica_thermal_advance(DT)
 TIME=TIME+DT
 enddo
 call lica_thermal_finalize()
end program
'''
    (output/'mod_rotor_motion.f90').write_text(stub);(output/'harness.f90').write_text(harness)
    names=['mod_common','mod_flowarray','mod_rotor_motion','thermal_core','lica_thermal_bridge','harness']
    with (output/'build.log').open('w') as log:
        for name in names:
            if name in ('mod_common','mod_flowarray'):(output/(name+'.f90')).write_bytes((args.source/'src'/(name+'.f90')).read_bytes())
            if name in ('thermal_core','lica_thermal_bridge'):(output/(name+'.f90')).write_bytes((ROOT/'src'/(name+'.f90')).read_bytes())
            subprocess.run([args.compiler,*FLAGS,'-fcheck=bounds','-c',name+'.f90','-o',name+'.o'],cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
        exe=output/'bridge_test.exe'
        subprocess.run([args.compiler,'-fopenmp',*[x+'.o' for x in names],'-o',str(exe)],cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    with (output/'solver.log').open('w') as log:subprocess.run([str(exe)],cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
    with (output/'thermal_restart.bin').open('rb') as stream:
        magic=stream.read(8);signature=stream.read(64).decode();dims=np.fromfile(stream,dtype='<i4',count=3)
        step=np.fromfile(stream,dtype='<i8',count=1)[0];clock=np.fromfile(stream,dtype='<f8',count=1)[0];native=np.fromfile(stream,dtype='<f8')
    t=m.initial.copy();v=benchmark_velocity(m,.02);backend=engine()
    for _ in range(100):
        adv,_,_=advection(m,t,v);t,_=backend.step(m,t,m.source+adv,.01)
    error=float(abs(t-native).max());history=np.loadtxt(output/'thermal_history.csv',skiprows=1,delimiter=',')
    result={'passed':error<1e-8 and abs(clock-1)<1e-12 and len(native)==m.n and magic==b'LICARST1' and signature==m.audit['config_sha256'],
            'max_python_native_difference_K':error,'native_time_s':float(clock),'thermal_steps':len(history),
            'maximum_energy_defect_J':float(abs(history[:,5]).max()),'scope':'Actual LICA array modules and compiled thermal hook; prescribed verification velocity, no momentum solve'}
    (ROOT/'verification').mkdir(exist_ok=True);atomic_json(ROOT/'verification/lica_bridge.json',result);print(json.dumps(result))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
