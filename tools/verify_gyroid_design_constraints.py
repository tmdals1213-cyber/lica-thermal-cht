"""Exercise real geometry constraints, including exact redundant cut rows."""
from pathlib import Path
import os,sys,json
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from lica_thermal.gyroid_cut import GyroidCut
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection


def main():
    p=psutil.Process();p.cpu_affinity([23]);p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    candidates=json.loads((ROOT/'verification/gyroid_designs_001.json').read_text())['candidates'];records=[]
    for case in candidates:
        g=GyroidCut(24,2,case['harmonic'],case['width_mod'],case['axial_ratio']).build()
        for phase in (1,2):
            stream=StreamGeometry(g,phase);op=SurfaceProjection(stream,995.7,.09/3600)
            rng=np.random.default_rng(843)
            _,flux,_,audit=op.project([rng.normal(0,.001,a.shape) for a in stream.areas],.0005)
            # The retained equations and every original occupied-cell equation
            # must satisfy the same tight conservation guards.
            assert audit['relative_local_mass_defect']<1e-8
            assert audit['relative_prescribed_flow_defect']<1e-8
            assert audit['max_wall_interpolation_residual_m_s']<1e-10
            rec=dict(id=case['id'],phase=phase,**op.audit,**audit);records.append(rec)
            print(json.dumps(dict(id=case['id'],phase=phase,null_rows=op.audit['null_mass_rows'],null_volume=op.audit['null_flux_volume_fraction'],mass_defect=audit['relative_local_mass_defect'])),flush=True)
            del op
    (ROOT/'verification/gyroid_design_constraints_001.json').write_text(json.dumps(dict(passed=True,cases=records),indent=2))


if __name__=='__main__':main()
