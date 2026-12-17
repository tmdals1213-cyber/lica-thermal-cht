"""Audit a predeclared fixed-Re SST wall-normal pair using saved native fields.

Fine cell averages are conservatively restricted to nested coarse cells.
Numerical pair sensitivity and each case's wall resolution remain distinct.
"""
from pathlib import Path
import argparse, json, os, sys
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json
from compare_native_sst_implementation import checked,sha
from run_native_sst_entrance import prepare_reference


def restrict_y(values,fine_edges,coarse_edges):
    """Conservative cell-average restriction along axis 1, no extrapolation."""
    f=np.asarray(fine_edges);c=np.asarray(coarse_edges)
    if (f.ndim!=1 or c.ndim!=1 or len(f)<2 or len(c)<2
            or values.ndim<2 or values.shape[1]!=len(f)-1 or not np.isfinite(values).all()
            or not np.isfinite(f).all() or not np.isfinite(c).all()
            or np.any(np.diff(f)<=0) or np.any(np.diff(c)<=0)):
        raise ValueError('Invalid field/edges for restriction')
    tolerance=1e-12*(f[-1]-f[0])
    indices=np.array([np.argmin(abs(f-edge)) for edge in c])
    if (np.any(abs(f[indices]-c)>tolerance) or indices[0]!=0 or indices[-1]!=len(f)-1
            or np.any(np.diff(indices)<1)):
        raise ValueError('Wall-normal meshes are not nested over identical bounds')
    dy=np.diff(f);out=np.empty((values.shape[0],len(c)-1,*values.shape[2:]))
    for j,(lo,hi) in enumerate(zip(indices[:-1],indices[1:])):
        out[:,j]=np.average(values[:,lo:hi],axis=1,weights=dy[lo:hi])
    return out


def compare(coarse,fine,plan_path):
    plan=json.loads(plan_path.read_text());limits=plan['acceptance']
    if coarse.resolve()!=(ROOT/plan['baseline']).resolve() or fine.resolve()!=(ROOT/plan['candidate']).resolve():
        raise ValueError('Cases do not match the predeclared pair')
    a,ra,rawa=checked(coarse);b,rb,rawb=checked(fine)
    for key in ['model','mode','height_m','length_m','span_m','bulk_velocity_m_s',
                'Re_H','nu_m2_s','rho_kg_m3','dt_s','inlet_k_m2_s2','inlet_omega_1_s',
                'body_acceleration_applied','initialization','analysis_mode','pressure_variable',
                'boundary_scope','outlet_backflow_reference_prescribed']:
        if a[key]!=b[key]:raise ValueError(f'Unmatched operating point or algorithm: {key}')
    if a['analysis_mode']!='steady' or a['shape'][1]>=b['shape'][1]:raise ValueError('Requires a coarse/fine steady pair')
    for cfg in [a,b]:
        if (cfg['bulk_velocity_m_s']!=plan['inlet_bulk_m_s'] or cfg['Re_H']!=plan['Re_H']
                or cfg['dt_s']!=plan['dt_s'] or cfg['inlet_k_m2_s2']!=plan['inlet_k_m2_s2']
                or cfg['inlet_omega_1_s']!=plan['inlet_omega_1_s']
                or cfg['length_m']/cfg['height_m']!=plan['length_over_height']):
            raise ValueError('Case differs from declared operating point')
    if [a['shape'][1],b['shape'][1]]!=plan['ny']:raise ValueError('Unexpected y grids')
    if set(a['compiled_source_sha256'])!=set(b['compiled_source_sha256']):raise ValueError('Source sets differ')
    for name,digest in a['compiled_source_sha256'].items():
        if name!='mod_common' and b['compiled_source_sha256'][name]!=digest:raise ValueError(f'Changed native algorithm: {name}')
    edges=[[np.fromstring(line,sep=' ')*.02 for line in (c/'grid.dat').read_text().splitlines()[2:5]] for c in [coarse,fine]]
    if any(not np.array_equal(edges[0][i],edges[1][i]) for i in [0,2]):raise ValueError('x/z mesh differs')
    fields=[raw.reshape(*cfg['shape'],11,order='F') for cfg,raw in [(a,rawa),(b,rawb)]]
    reference_checks=[]
    for case,cfg,field,edge in zip([coarse,fine],[a,b],fields,edges):
        for axis in range(3):
            expected=.5*(edge[axis][1:]+edge[axis][:-1]);shape=[1,1,1];shape[axis]=len(expected)
            if not np.allclose(field[...,axis],expected.reshape(shape),atol=1e-13,rtol=1e-12):raise ValueError('Field coordinates differ from grid')
        source=Path(cfg['periodic_reference'])
        if sha(source/'rans_profile.csv')!=cfg['periodic_reference_sha256']:raise ValueError('Reference profile changed')
        original,ref,y,bulk,metadata=prepare_reference(source,cfg['shape'][1]//2,cfg['bulk_velocity_m_s'])
        if original['acceleration_m_s2']!=cfg['reference_pressure_acceleration_m_s2']:raise ValueError('Reference gradient differs')
        if not np.array_equal(y,edge[1]):raise ValueError('Reference wall grid differs')
        reference_checks.append(metadata)
    aa,fb=fields;bb=restrict_y(fb,edges[1][1],edges[0][1]);h=a['height_m'];bulk=a['bulk_velocity_m_s']
    x=aa[:,0,0,0];y=aa[0,:,0,1]
    lo,hi=limits['comparison_window_x_over_H'];mask=(x/h>=lo)&(x/h<=hi)
    if mask.sum()<3:raise ValueError('Insufficient comparison stations')
    dx,dy,dz=[np.diff(e) for e in edges[0]]
    weights=dx[:,None,None]*dy[None,:,None]*dz[None,None,:];weights=weights[mask]
    av,bv=aa[mask],bb[mask]
    rms=lambda q:float(np.sqrt(np.average(q*q,weights=weights)))
    metrics={}
    for name,col,limit in [('U',3,limits['U_RMS_over_bulk_limit']),('k',8,limits['k_relative_RMS_limit']),('nu_t',10,limits['eddy_viscosity_relative_RMS_limit'])]:
        scale=bulk if col==3 else rms(bv[...,col]);value=rms(av[...,col]-bv[...,col])/scale
        metrics[name]=dict(relative_RMS=value,limit=limit,passed=value<limit)
    core=(y/h>=.1)&(y/h<=.9);ac=av[...,9][:,core,:];bc=bv[...,9][:,core,:];wc=weights[:,core,:]
    value=float(np.sqrt(np.average((ac-bc)**2,weights=wc)/np.average(bc**2,weights=wc)))
    metrics['omega_central_80_percent']=dict(relative_RMS=value,limit=limits['central_band_omega_relative_RMS_limit'],passed=value<limits['central_band_omega_relative_RMS_limit'])
    diagnostics={name:rms(av[...,col]-bv[...,col])/bulk for name,col in [('V_RMS_over_bulk',4),('W_RMS_over_bulk',5)]}
    pa=av[...,6]-np.average(av[...,6],weights=weights);pb=bv[...,6]-np.average(bv[...,6],weights=weights)
    diagnostics['aligned_modified_pressure_RMS_Pa']=rms(pa-pb)
    # Recompute each native wall derivative and slope; do not infer wall stress
    # from the restricted profile, whose first cell covers a different distance.
    cases=[];lower,upper=limits['pressure_gradient_window_x_over_H'];fit=(x/h>=lower)&(x/h<=upper)
    if fit.sum()<3:raise ValueError('Insufficient pressure-fit stations')
    far=(x>=.8*a['length_m'])&(x<=.9*a['length_m'])
    for cfg,result,field,edge in zip([a,b],[ra,rb],fields,edges):
        area=np.outer(np.diff(edge[1]),np.diff(edge[2]));section=np.average(field[...,6],axis=(1,2),weights=np.broadcast_to(area,field[...,6].shape))
        slope=-float(np.polyfit(x[fit],section[fit],1)[0])
        planar=field.mean(axis=2);distance=np.array([planar[0,0,1],h-planar[0,-1,1]])
        wall=cfg['nu_m2_s']*planar[...,3][:,[0,-1]]/distance
        cf=2*wall[far].mean(axis=0)/bulk**2;yplus=float((distance*np.sqrt(abs(wall))/cfg['nu_m2_s']).max())
        if not np.allclose(cf,result['farfield_wall_Cf'],rtol=1e-11,atol=1e-14) or not np.isclose(yplus,result['maximum_first_cell_yplus'],rtol=1e-11):raise ValueError('Saved wall receipt differs from actual field')
        if not np.isclose(slope,result['farfield_modified_pressure_gradient_Pa_m'],rtol=1e-11):raise ValueError('Saved slope differs from actual field')
        cases.append(dict(pressure_gradient_Pa_m=slope,farfield_wall_Cf=cf.tolist(),maximum_first_cell_yplus=yplus,original_case_passed=result['passed']))
    slope_change=abs(cases[0]['pressure_gradient_Pa_m']/cases[1]['pressure_gradient_Pa_m']-1)
    cf_change=float(abs(np.array(cases[0]['farfield_wall_Cf'])/cases[1]['farfield_wall_Cf']-1).max())
    metrics['pressure_gradient']=dict(relative_change=slope_change,limit=limits['pressure_gradient_relative_change_limit'],passed=slope_change<limits['pressure_gradient_relative_change_limit'])
    metrics['wall_Cf']=dict(relative_change=cf_change,limit=limits['farfield_wall_Cf_relative_change_limit'],passed=cf_change<limits['farfield_wall_Cf_relative_change_limit'])
    sensitivity=all(m['passed'] for m in metrics.values());wall_pass=all(c['maximum_first_cell_yplus']<limits['maximum_first_cell_yplus'] for c in cases)
    return dict(passed=sensitivity and wall_pass and ra['passed'] and rb['passed'],pair_sensitivity_passed=sensitivity,wall_resolution_passed=wall_pass,
        coarse=str(coarse.resolve()),fine=str(fine.resolve()),metrics=metrics,diagnostics=diagnostics,cases=cases,reference_checks=reference_checks,
        contract=limits,plan_sha256=sha(plan_path),tool_sha256=sha(Path(__file__)),complete_entrance_gate=False,
        evidence_sha256={str(c.resolve()):{name:sha(c/name) for name in ['case.json','result.json','open_sst_fields.csv','grid.dat','completion.dat']} for c in [coarse,fine]},
        scope='Fixed-Re wall-normal pair with conservative restriction; case failures remain. No observed asymptotic order, x/time or full entrance gate is inferred.')


if __name__=='__main__':
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--fine',type=Path,required=True)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=compare(a.coarse,a.fine,a.plan);atomic_json(a.output,report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)
