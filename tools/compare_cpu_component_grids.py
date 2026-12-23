"""Compare completed matched HX inputs; two grids do not certify convergence."""
from pathlib import Path
import argparse,json,hashlib

def main():
    p=argparse.ArgumentParser();p.add_argument('--coarse',type=Path,required=True);p.add_argument('--fine',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report={'state':'blocked_by_component','scope':'Two-grid sensitivity only; no asymptotic-order or mesh-independence claim'}
    try:
        c=json.loads(a.coarse.read_text());f=json.loads(a.fine.read_text())
        if not all(v.get('passed') and len(v['flows'])==2 and all(s['nonlinear_residual']<=1e-7 for s in v['flows']) for v in (c,f)):
            raise ValueError('Both complete two-stream results required')
        for key in ('component','pitch_mm','flow_L_min','projection_metric','advection','inlet_profile','physical_refinement','steady_method'):
            if c['input'][key]!=f['input'][key]:raise ValueError('Physical/numerical input mismatch: '+key)
        if not c['input']['h_mm']>f['input']['h_mm']:raise ValueError('Expected finer second grid')
        report.update(state='complete',coarse_h_mm=c['input']['h_mm'],fine_h_mm=f['input']['h_mm'],
            sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (a.coarse,a.fine)},metrics={})
        for name,cv,fv in [('heat_transfer_W',c['heat_transfer_W'],f['heat_transfer_W'])]+[
            (s+'_total_pressure_drop_Pa',c['pressure'][s]['total_pressure_drop_Pa'],f['pressure'][s]['total_pressure_drop_Pa']) for s in ('hot','cold')]:
            if cv<=0 or fv<=0:raise ValueError('Positive heat/pressure metric required')
            report['metrics'][name]={'coarse':cv,'fine':fv,'fine_vs_coarse_percent':100*(fv/cv-1)}
    except (OSError,ValueError,KeyError) as exc:
        report.update(state='blocked_by_component',reason=str(exc));report.pop('metrics',None)
    a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(a.output)
    print(json.dumps({'state':report['state'],'output':str(a.output)}))

if __name__=='__main__':main()
