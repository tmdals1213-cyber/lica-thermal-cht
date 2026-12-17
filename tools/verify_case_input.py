"""Preflight acceptance/rejection and immutable STL package checks; no solver jobs."""
from copy import deepcopy
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.case_input import compile_case,check_package
from lica_thermal.model import build
from lica_thermal.runner import atomic_json
from run_cht_case import prepare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-output',type=Path,default=ROOT/'verification/case_input_assets_001')
    parser.add_argument('--output',type=Path,default=ROOT/'verification/case_input.json')
    args=parser.parse_args()
    spec=json.loads((ROOT/'cases/cht_cylindrical_pin.json').read_text(encoding='utf-8'));checks=[]
    compiled,audit=compile_case(spec);m=build(compiled['thermal_model'])
    assert audit['fluid_components']==1 and audit['solid_cells']>0
    assert compiled['fluid']['rho_kg_m3']==101325/(287.05*300)
    checks.append(dict(name='cylindrical_geometry_and_EOS_compilation',passed=True))

    def reject(name,change,contains):
        case=deepcopy(spec);change(case)
        try:compile_case(case)
        except ValueError as exc:
            assert contains.lower() in str(exc).lower(),(name,str(exc))
            checks.append(dict(name=name,passed=True,error=str(exc)));return
        raise AssertionError(f'Unsupported input accepted: {name}')

    reject('unknown_physics',lambda c:c['physics'].update(radiation=True),'unsupported')
    reject('physical_transient',lambda c:c['physics'].update(mode='transient'),'supported physics')
    reject('gravity',lambda c:c['physics'].update(gravity_m_s2=[0,-9.81,0]),'gravity')
    reject('unsupported_Prt',lambda c:c['physics'].update(Pr_t=.7),'Pr_t')
    reject('odd_Ny',lambda c:c['mesh']['cells'].__setitem__(1,13),'even Ny')
    reject('fractional_cells',lambda c:c['mesh']['cells'].__setitem__(0,24.5),'integer')
    reject('nonfinite_material',lambda c:c['materials']['air'].update(k_W_mK=float('nan')),'finite')
    reject('anisotropic_material',lambda c:c['materials']['pin'].update(k_tensor=[[1,0,0],[0,1,0],[0,0,1]]),'unsupported')
    reject('missing_contact',lambda c:c['geometry'].update(contacts=[]),'explicit contact')
    reject('unsupported_wall_flow',lambda c:c['boundaries']['ymax']['flow'].update(type='slip'),'no_slip')
    reject('periodic_heat_conflict',lambda c:c['boundaries']['zmax'].update(thermal={'type':'adiabatic'}),'periodic')
    reject('inlet_temperature_sign',lambda c:c['boundaries']['xmin']['thermal'].update(inflow_K=-1),'invalid sign')
    reject('outlet_pressure_silently_ignored',lambda c:c['boundaries']['xmax']['flow'].update(pressure_Pa=0),'unsupported')
    def stretch(c):
        c['mesh']={'edges_m':deepcopy(compiled['thermal_model']['mesh']['edges_m'])}
        c['mesh']['edges_m'][0][2]+=.0001
    reject('stretched_grid',stretch,'uniform spacing')
    def split(c):
        c['geometry']['bodies'][1]['geometry']=dict(type='box',lower_m=[.04,0,0],upper_m=[.048,.012,.016])
    reject('disconnected_throughflow',split,'every fluid component')
    def seam(c):
        c['geometry']['bodies'][1]['geometry']=dict(type='box',lower_m=[.024,0,0],upper_m=[.048,.006,.003])
    reject('periodic_material_seam',seam,'periodic z seam')
    def opening(c):
        c['geometry']['bodies'][1]['geometry']=dict(type='box',lower_m=[0,0,.006],upper_m=[.004,.006,.01])
    reject('nonextruded_opening',opening,'two adjacent x planes')

    # Existing finite-fin fields must map to exactly the same geometry/material
    # operator through the new interface, with only explicit input translation.
    previous=json.loads((ROOT/'cases/lowmach_finite_fin.json').read_text(encoding='utf-8'))
    old=previous['thermal_model'];parity=deepcopy(spec)
    parity['mesh']=old['mesh'];parity['materials']['pin']=old['materials']['fin']
    parity['geometry']['bodies'][1]=dict(name='pin',material='pin',geometry=old['bodies'][1]['geometry'])
    parity['geometry']['contacts'][0]['resistance_m2K_W']=0.
    new,_=compile_case(parity);oldmodel=build(old);newmodel=build(new['thermal_model'])
    assert np.array_equal(oldmodel.labels,newmodel.labels)
    assert all(np.array_equal(getattr(oldmodel,k),getattr(newmodel,k)) for k in ['g','capacity','conductivity','source','bcdiag'])
    checks.append(dict(name='existing_fin_operator_preserved_exactly',passed=True))

    # Exercise packaged STL resolution using the already installed VTK, including
    # execution rejection after an asset is changed. Keep test artifacts as evidence.
    local=json.loads((ROOT/'private/local_environment.json').read_text(encoding='utf-8'))
    if local.get('vtk_module_dir'):sys.path.insert(0,local['vtk_module_dir'])
    import vtk
    out=args.assets_output.resolve();out.mkdir(parents=True,exist_ok=False)
    cube=vtk.vtkCubeSource();cube.SetBounds(.024,.048,0,.006,.006,.010);cube.Update()
    triangles=vtk.vtkTriangleFilter();triangles.SetInputConnection(cube.GetOutputPort());triangles.Update()
    writer=vtk.vtkSTLWriter();writer.SetFileName(str(out/'pin.stl'));writer.SetInputConnection(triangles.GetOutputPort());writer.Write()
    stl=deepcopy(parity);stl['geometry']['bodies'][1]['geometry']=dict(type='stl',file='pin.stl',scale_to_m=1.)
    atomic_json(out/'case.json',stl);receipt=prepare(out/'case.json',out/'prepared');check_package(out/'prepared')
    assert receipt['solid_cells']==int((~oldmodel.fluid).sum())
    asset=out/'prepared/assets/body_001.stl';asset.write_bytes(asset.read_bytes()+b'changed')
    try:check_package(out/'prepared')
    except ValueError as exc:
        assert 'changed' in str(exc);checks.append(dict(name='STL_snapshot_and_tamper_rejection',passed=True))
    else:raise AssertionError('Modified packaged STL was accepted')
    report=dict(passed=all(c['passed'] for c in checks),checks=checks,
        scope='Input translation, topology/material/boundary rejection and immutable package checks; no physics accuracy claim')
    atomic_json(args.output,report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
