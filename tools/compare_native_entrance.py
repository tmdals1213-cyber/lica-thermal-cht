"""Keep entrance x/y/time/outlet-length sensitivity as separate acceptance checks."""
from pathlib import Path
import argparse,json,os,sys
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cases',type=Path,nargs='+')
    p.add_argument('--axis',choices=('x','y','dt','length'),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if len(a.cases)<2 or (a.axis=='dt' and len(a.cases)<3):raise ValueError('At least two cases, or three for timestep self-convergence, required')
    records=[];identity=None
    for folder in a.cases:
        cfg=json.loads((folder/'case.json').read_text());result=json.loads((folder/'result.json').read_text())
        if not result.get('passed'):raise ValueError('Unaccepted case: '+str(folder))
        mode=cfg.get('analysis_mode','steady')
        if mode!=('fixed_time_transient' if a.axis=='dt' else 'steady'):raise ValueError('Wrong steady/transient audit mode')
        common={k:cfg[k] for k in ('model','height_m','span_m','nu_m2_s','rho_kg_m3','bulk_velocity_m_s','Re_H','boundary_scope')}
        common['algorithm_sources']={k:v for k,v in cfg['compiled_source_sha256'].items() if k!='mod_common'}
        if a.axis!='length':common['length_m']=cfg['length_m']
        if a.axis!='dt':common['dt_s']=cfg['dt_s']
        if a.axis in ('y','dt'):common['nx']=cfg['shape'][0]
        if a.axis in ('x','dt','length'):common['ny']=cfg['shape'][1]
        common['nz']=cfg['shape'][2]
        if a.axis=='dt':common['time_s']=cfg['transient_end_s']
        if identity is None:identity=common
        if common!=identity:raise ValueError('Physics, algorithm or non-refined control differs')
        raw=np.loadtxt(folder/'flow.csv',delimiter=',',skiprows=1)
        field=raw.reshape(*cfg['shape'],7,order='F').mean(axis=2)
        if not np.isfinite(field).all():raise ValueError('Nonfinite comparison fields')
        key={'x':cfg['shape'][0],'y':cfg['shape'][1],'dt':cfg['dt_s'],'length':cfg['length_m']}[a.axis]
        records.append({'folder':folder,'cfg':cfg,'result':result,'field':field,'key':key})
    records.sort(key=lambda r:r['key'],reverse=a.axis=='dt')
    if len({r['key'] for r in records})!=len(records):raise ValueError('Duplicate refinement level')
    differences=[]
    for coarse,fine in zip(records[:-1],records[1:]):
        c=coarse['field'];f=fine['field'];cfg=coarse['cfg'];x=c[:,0,0];y=c[0,:,1]
        if a.axis=='length':
            # A longer domain must preserve its upstream cells, not merely use
            # the same number of cells with twice the streamwise spacing.
            fx=f[:,0,0];fy=f[0,:,1]
            if len(fx)<len(x) or not np.allclose(fx[:len(x)],x,rtol=0,atol=1e-12*cfg['height_m']) or not np.array_equal(fy,y):
                raise ValueError('Domain extension changed the common upstream mesh')
            keep=x<=cfg['length_m']-2*cfg['height_m'];x=x[keep];c=c[keep]
        points=np.stack(np.meshgrid(x,y,indexing='ij'),axis=-1)
        compare=RegularGridInterpolator((f[:,0,0],f[0,:,1]),f,bounds_error=True)(points)
        if a.axis=='length':
            # Outlet pressure gauges are at different x positions. Compare
            # pressure differences anchored in the common interior instead.
            c=c.copy();compare=compare.copy();anchor=len(x)//2
            c[:,:,6]-=c[anchor,:,6].mean();compare[:,:,6]-=compare[anchor,:,6].mean()
        pressure_scale=12*cfg['rho_kg_m3']*cfg['nu_m2_s']*cfg['bulk_velocity_m_s']*cfg['length_m']/cfg['height_m']**2
        delta={name:float(np.sqrt(np.mean((c[:,:,col]-compare[:,:,col])**2))/scale)
               for name,col,scale in (('u',3,cfg['bulk_velocity_m_s']),('v',4,cfg['bulk_velocity_m_s']),('pressure',6,pressure_scale))}
        if a.axis!='dt':
            for name in ('L98_m','L99_m'):
                target=fine['result'][name]
                if target is None or target<=0:raise ValueError('Development length is not resolved')
                delta[name+'_relative']=abs(coarse['result'][name]-target)/target
        differences.append({'coarser':str(coarse['folder']),'finer':str(fine['folder']),'scaled_RMS_or_relative_change':delta})
    finest=differences[-1]['scaled_RMS_or_relative_change'];orders={}
    passed=all(finest[name]<.01 for name in ('u','v','pressure'))
    if a.axis=='dt':
        ratios=[records[j]['key']/records[j+1]['key'] for j in range(len(records)-1)]
        if not np.allclose(ratios,ratios[0],rtol=1e-12) or ratios[0]<=1:raise ValueError('Timestep levels must use one refinement ratio')
        for name in ('u','v','pressure'):
            e0=differences[-2]['scaled_RMS_or_relative_change'][name];e1=finest[name]
            floor=max(e0,e1)<1e-11;order=float(np.log(e0/e1)/np.log(ratios[-1])) if min(e0,e1)>0 else None
            orders[name]={'observed_order':order,'roundoff_floor':floor}
            passed=passed and (floor or (order is not None and order>.7 and e1<e0))
    else:
        limit=.01 if a.axis=='length' else .02
        passed=passed and finest['L98_m_relative']<limit and finest['L99_m_relative']<limit
    report={'passed':bool(passed),'axis':a.axis,'cases':[{'folder':str(r['folder']),'level':r['key'],'shape':r['cfg']['shape']} for r in records],
            'differences':differences,'timestep_orders':orders,'complete_entrance_gate':False,
            'scope':'One isolated entrance sensitivity axis. Other spatial/time/domain and independent-reference checks are not implied.'}
    atomic_json(a.output,report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
