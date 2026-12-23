"""Geometric and discrete-conservation checks for the CPU reference plate."""
from pathlib import Path
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection


def main():
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    for h in (1.,.5):
        g=ComponentCut('cold_plate',h,cold_plate_layout='rectangular_headers').build()
        check('analytic_water_volume_'+str(h),abs(g.volume[1].sum()/3.92e-6-1)<1e-12)
        check('analytic_heat_transfer_area_'+str(h),abs(g.patches['area'].sum()/.004584-1)<1e-12)
        check('only_full_or_empty_cells_'+str(h),np.all((g.volume==0)|(g.volume==g.h**3)))
        check('analytic_port_area_'+str(h),abs(g.faces[0][1,0].sum()/.000152-1)<1e-12)
        for axis in range(3):
            lo=[slice(None)]*3;hi=lo.copy();inside=lo.copy()
            lo[axis]=slice(None,-1);hi[axis]=slice(1,None);inside[axis]=slice(1,-1)
            face=g.faces[axis][(1,*inside)]>0
            check('no_face_to_absent_fluid_%s_%s'%(h,axis),np.all(~face|((g.volume[1][tuple(lo)]>0)&(g.volume[1][tuple(hi)]>0))))
        if h==1.:
            profile=lambda p:np.maximum(0,1-((p[:,1]-.005)/.002)**2)*np.maximum(0,1-((p[:,2]-.020)/.019)**2)
            project=SurfaceProjection(StreamGeometry(g,1),995.7,.2/60000*995.7,inlet_profile=profile,projection_metric='fluid')
            rng=np.random.default_rng(17)
            faces,flux,pressure,audit=project.project([rng.normal(0,.01,a.shape) for a in project.g.areas],.0005)
            check('projection_all_cells_mass_balance',abs(project.D@project.pack(flux)).max()<1e-8*project.inlet_speed*g.h**2)
            check('projection_no_solid_flux',all(np.max(abs(v[a==0]),initial=0)==0 for v,a in zip(flux,project.g.areas)))
            check('stations_identical_net_flow',np.ptp(flux[0].sum(axis=(1,2)))<1e-12)
            old_flux=flux[0][0].sum();project.set_mass_flow(project.mass_flow*.4)
            _,flux2,_,_=project.project([np.zeros_like(a) for a in project.g.areas],.0005)
            check('prescribed_profile_continuation_scales_mass',abs(flux2[0][0].sum()/old_flux-.4)<1e-10)
    # The selected conservative donor correction equals a single shared
    # upwind flux and telescopes, including velocity sign changes.
    q=rng.normal(size=100);a=rng.normal(size=100);right=np.roll(q,-1)
    flux=.5*a*(q+right)-.5*abs(a)*(right-q)
    check('donor_face_flux_equals_upwind',np.allclose(flux,a*np.where(a>=0,q,right)))
    check('donor_periodic_flux_conserves',abs(np.sum(flux-np.roll(flux,1)))<1e-12)
    report=dict(passed=True,count=len(checks),checks=checks,scope='Implementation and conservation checks; no mesh-independence or device accuracy claim')
    (ROOT/'verification/cpu_cartesian_checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
