"""Fit and audit actual smaller/graded cells at a fixed background mesh."""
from pathlib import Path
import os,sys,json,gc,time
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from scipy.optimize import brentq
from lica_thermal.gyroid_cut import GyroidCut
from prepare_gyroid_designs import audit_geometry


def main():
    proc=psutil.Process();proc.cpu_affinity([23]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    out=ROOT/'verification/gyroid_microstructure_001';out.mkdir(exist_ok=False)
    baseline24=GyroidCut(24).build()
    with np.load(ROOT/'runs/gyroid_deterministic_001/geometry.npz') as old:
        assert np.array_equal(baseline24.volume,old['volume']) and np.array_equal(baseline24.node_field,old['node_field'])
        assert all(np.array_equal(baseline24.faces[d],old['area_'+str(d)]) for d in range(3))
    del baseline24;gc.collect()
    baseline=GyroidCut(48).build();target=baseline.volume[1:].sum();records=[]
    candidates=[('M1',1.5,1.5,0.,'Uniform 5.33 mm cells'),('M2',2.,2.,0.,'Uniform 4 mm cells'),
        ('M3',1.,2.,0.,'8 mm axial / 4 mm transverse'),('M4',1.,1.,1.,'8 mm ports / 4 mm nominal centre')]
    for name,axial,transverse,grade,label in candidates:
        started=time.monotonic();cache={}
        def error(w):
            g=GyroidCut(48,2,0.,w,axial,transverse,grade).build();err=float(g.volume[1:].sum()/target-1)
            print(json.dumps(dict(id=name,trial_width_mod=w,volume_error=err)),flush=True)
            cache.clear();cache.update(w=w,g=g);return err
        try:
            width=brentq(error,-.35,.35,xtol=1e-8)
            g=cache['g'] if cache['w']==width else GyroidCut(48,2,0.,width,axial,transverse,grade).build()
            audit=audit_geometry(g);volume_error=float(g.volume[1:].sum()/target-1)
            assert abs(volume_error)<1e-7
            port_diff=max(float(np.max(abs(g.faces[0][1:,i]-baseline.faces[0][1:,i]))) for i in (0,-1))
            if grade:assert port_diff<1e-18
            record=dict(id=name,label=label,passed=True,n=48,core_periods=2,harmonic=0.,width_mod=width,axial_ratio=axial,
                transverse_ratio=transverse,grade=grade,geometry=audit,relative_fluid_volume_error=volume_error,
                max_port_area_difference_m2=port_diff,port_scope='Baseline ports retained' if grade else 'Cell-pattern ports; envelope and imposed flow retained, apertures differ',
                port_area_m2=[g.faces[0][p,0].sum() for p in (1,2)],elapsed_s=time.monotonic()-started)
            folder=out/name;folder.mkdir();g.save(folder/'geometry.npz');(folder/'geometry_audit.json').write_text(json.dumps(g.audit,indent=2))
        except Exception as exc:record=dict(id=name,label=label,passed=False,error=type(exc).__name__+': '+str(exc))
        records.append(record);(out/'result.json').write_text(json.dumps(dict(baseline_unchanged=True,baseline=baseline.audit,candidates=records),indent=2))
        print(json.dumps({k:v for k,v in record.items() if k!='geometry'}),flush=True);cache.clear();gc.collect()
    if not all(r['passed'] for r in records):raise RuntimeError('One or more microstructure geometries failed preflight')


if __name__=='__main__':main()
