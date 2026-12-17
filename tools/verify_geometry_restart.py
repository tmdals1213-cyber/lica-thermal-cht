"""Exercise STL import, strict interface input, and thermal restart equivalence."""
from pathlib import Path
import argparse,copy,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy import sparse
from lica_thermal.model import build,advection,benchmark_velocity
from lica_thermal.runner import atomic_json,engine


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser();p.add_argument('--vtk-module-dir',type=Path);args=p.parse_args()
    if args.vtk_module_dir:sys.path.append(str(args.vtk_module_dir))
    import vtk
    folder=ROOT/'verification';folder.mkdir(exist_ok=True)
    original=json.loads((ROOT/'cases/contact_cooling.json').read_text());m=build(original)
    cube=vtk.vtkCubeSource();cube.SetBounds(0,.01,0,.01,0,.01);cube.Update()
    tri=vtk.vtkTriangleFilter();tri.SetInputConnection(cube.GetOutputPort());tri.Update()
    writer=vtk.vtkSTLWriter();writer.SetFileName(str(folder/'synthetic_slab.stl'));writer.SetInputData(tri.GetOutput());writer.Write()
    stl=copy.deepcopy(original);stl['bodies'][0]['geometry']={'type':'stl','file':'synthetic_slab.stl','scale_to_m':1}
    imported=build(stl,folder)
    label_equal=bool(np.array_equal(m.labels,imported.labels));operator_equal=bool(np.array_equal(m.g,imported.g))
    missing=copy.deepcopy(original);missing['contacts']=[];rejected=False
    try:build(missing)
    except ValueError:rejected=True
    # The continuation consumes a serialised temperature state; match uninterrupted execution.
    backend=engine();t=m.initial.copy()
    for _ in range(100):t,_=backend.step(m,t,m.source,.02)
    middle=m.initial.copy()
    for _ in range(50):middle,_=backend.step(m,middle,m.source,.02)
    np.savez_compressed(folder/'restart_test.npz',temperature_K=middle,time_s=1.,step=50,config_sha256=m.audit['config_sha256'])
    with np.load(folder/'restart_test.npz') as checkpoint:resumed=checkpoint['temperature_K'].copy()
    for _ in range(50):resumed,_=backend.step(m,resumed,m.source,.02)
    error=float(abs(t-resumed).max())
    result={'passed':label_equal and operator_equal and rejected and error==0,
            'closed_STL_matches_analytic_box':label_equal,'STL_operator_matches':operator_equal,
            'unspecified_solid_contact_rejected':rejected,'restart_max_difference_K':error,
            'scope':'Synthetic closed STL and fixed geometry; no guarantee for arbitrary CAD quality or unresolved features'}
    atomic_json(folder/'geometry_restart.json',result);print(json.dumps(result))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
