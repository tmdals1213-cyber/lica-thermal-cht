"""Fully-developed heated-channel reference using converged RANS velocity/nut.

The streamwise energy gradient is retained as rho cp U*dTb/dx. This is a reduced
fully-developed energy problem, not spatial entrance-flow CFD or CHT. Compare the
actual Fortran diffusion core with a separate banded solve and laminar exact Nu.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,hashlib,json,os,sys
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import diags
from lica_thermal.channel_rans import geometry,solve_field
from lica_thermal.runner import engine,atomic_json


def energy(edges,u,nut,pr_t,nu=1e-5,pr=.71,rhocp=1206.,wall_heat_flux=100.):
    width=np.diff(edges);height=edges[-1];bulk=float(u@width/height)
    axial_gradient=wall_heat_flux/(rhocp*bulk*height)
    molecular_k=rhocp*nu/pr;conductivity=molecular_k+rhocp*nut/pr_t
    theta,band,rhs=solve_field(edges,conductivity,molecular_k,rhocp*u*axial_gradient)
    # Feed the same finite-volume operator to the native CG implementation.
    g=-band[0,1:];adj=diags([g,g],[-1,1],shape=(len(u),len(u))).tocsr()
    bc=band[1]-np.asarray(adj.sum(axis=1)).ravel()
    model=SimpleNamespace(g=adj.data,col=adj.indices.astype(np.int32),row=adj.indptr.astype(np.int32),capacity=rhocp*width,bcdiag=bc)
    # Solve the positive wall-to-fluid temperature difference, avoiding large
    # cancellation of a uniform 350 K offset in a tightly converged steady solve.
    wall_temperature=350.
    native_theta,meta=engine().step(model,np.ones(len(u)),rhs,1e14,tolerance=1e-12,max_iterations=20000)
    temperature=wall_temperature-native_theta
    reference=wall_temperature-theta;error=float(abs(temperature-reference).max())
    bulk_delta=float(theta@(u*width)/(u@width));nu_result=4*height*wall_heat_flux/(molecular_k*bulk_delta)
    actual_wall_flux=molecular_k*(wall_temperature-temperature[0])/(.5*width[0])
    balance=float(abs(actual_wall_flux-wall_heat_flux)/wall_heat_flux)
    return {'Nu_Dh':float(nu_result),'bulk_velocity_m_s':bulk,'bulk_temperature_gradient_K_m':axial_gradient,
            'wall_to_bulk_temperature_difference_K':bulk_delta,'native_vs_direct_max_error_K':error,
            'wall_heat_balance_relative_error':balance,'Pr_t':pr_t,
            'passed':error<1e-7 and balance<1e-7},temperature


def main():
    import psutil
    process=psutil.Process();process.cpu_affinity(process.cpu_affinity()[:2])
    if os.name=='nt':process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rans-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);laminar=[]
    for n in (32,64,128):
        edges,y,dy=geometry(n,.01,0)
        # Exact cell average of the prescribed parabolic laminar profile.
        u=.1*(2*y/.01-(y*y+dy*dy/12)/.01**2)
        result,temp=energy(edges,u,np.zeros(n),.9)
        coefficient=1206*.1*result['bulk_temperature_gradient_K_m']/(1206*1e-5/.71)
        exact_theta=coefficient*((2*.01/3)*y-y**3/(3*.01)+y**4/(12*.01**2))
        result['temperature_profile_max_error_K']=float(abs((350-temp)-exact_theta).max())
        result['cells']=n;result['Nu_relative_error']=abs(result['Nu_Dh']/(140/17)-1);laminar.append(result)
    spec=json.loads((a.rans_run/'case.json').read_text());run=json.loads((a.rans_run/'status.json').read_text())
    if not run.get('passed'):raise ValueError('RANS must pass its numerical checks first')
    fields_path=a.rans_run/f"ny{max(spec['grids'])}/fields.npz";fields=np.load(fields_path);turbulent=[]
    for pr_t in (.7,.9,1.1):
        result,temp=energy(fields['edges_m'],fields['u_m_s'],fields['nu_t_m2_s'],pr_t,nu=spec['nu_m2_s'])
        turbulent.append(result);np.savez_compressed(a.output/f'temperature_prt_{pr_t:.1f}.npz',y_m=fields['y_m'],temperature_K=temp)
    errors=[x['Nu_relative_error'] for x in laminar]
    profile_errors=[x['temperature_profile_max_error_K'] for x in laminar]
    order=float(np.log2(profile_errors[0]/profile_errors[1]))
    report={'passed':all(x['passed'] for x in laminar+turbulent) and order>1.8 and errors[-1]<1e-4,
            'laminar_analytic_Nu':140/17,'laminar':laminar,'laminar_temperature_profile_order':order,
            'Nu_error_note':'Integral Nu superconverges for this polynomial fixture; this is not a fourth-order field discretization.',
            'rans_heat_flux_sensitivity':turbulent,
            'flow_input_sha256':hashlib.sha256(fields_path.read_bytes()).hexdigest(),
            'scope':'Fluid-only thermally fully-developed channel reference. Actual Fortran heat operator; RANS U/nu_t imported from wall-normal transport benchmark. Constant isotropic Pr_t closure; not CHT, not native 3D coupled RANS, not heat-transfer model validation.'}
    atomic_json(a.output/'result.json',report);atomic_json(ROOT/'verification/internal_convection.json',report)
    print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
