"""Two distinct curved ports: prescribed profile, no-slip and mass closure."""
from pathlib import Path
import os,sys,json,gc
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='2')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.component_geometry import ComponentCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection


def main():
    p=psutil.Process();p.cpu_affinity(p.cpu_affinity()[:2]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    g=ComponentCut('exchanger',1.).build();checks=[];records=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    for phase in (1,2):
        cy=.020 if phase==1 else .008
        profile=lambda p:np.maximum(0,1-((p[:,1]-cy)**2+(p[:,2]-.014)**2)/.004**2)
        project=SurfaceProjection(StreamGeometry(g,phase),995.7,.0016595,inlet_profile=profile,projection_metric='fluid_cut_test',physical_refinement=True)
        rng=np.random.default_rng(30+phase)
        for amplitude in (0.,.01):
            raw=[rng.normal(0,amplitude,a.shape) for a in project.g.areas];faces,flux,pressure,audit=project.project(raw,.0005)
            label='%s_%s'%(phase,amplitude)
            check('mass_all_cells_'+label,audit['relative_all_cell_mass_defect']<1e-8)
            check('inlet_mass_'+label,audit['relative_prescribed_flow_defect']<1e-8)
            check('wall_interpolation_'+label,audit['max_wall_interpolation_residual_m_s']<1e-10)
            check('nonnegative_prescribed_inlet_'+label,flux[0][0].min()>-1e-16)
            check('no_flux_outside_phase_'+label,all(np.max(abs(f[a==0]),initial=0)==0 for f,a in zip(flux,project.g.areas)))
            check('all_station_throughflows_equal_'+label,np.ptp(flux[0].sum(axis=(1,2)))<1e-12)
            records.append(dict(phase=phase,amplitude=amplitude,audit=audit))
        del project;gc.collect()
    report=dict(passed=True,count=len(checks),checks=checks,records=records,scope='Curved-geometry boundary/conservation checks, not evidence of mesh-independent momentum accuracy')
    (ROOT/'verification/hx_boundary_checks_001.json').write_text(json.dumps(report,indent=2));print(json.dumps({'passed':True,'count':len(checks)}),flush=True)

if __name__=='__main__':main()
