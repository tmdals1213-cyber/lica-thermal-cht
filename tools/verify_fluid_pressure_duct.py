"""Square-duct physical pressure check for the actual native surface adapter."""
from pathlib import Path
import os,sys,json,time,argparse
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,psutil
from types import SimpleNamespace
from lica_thermal.gyroid_ibm import StreamGeometry,SurfaceProjection
from lica_thermal.gyroid_native import NativeGyroid
from lica_thermal.steady_globalized import solve
from lica_thermal.gyroid_exchanger import WATER,MU
from build_gyroid_native import build


def duct(n):
    h=.008/n;shape=(3*n,n+2,n+2);edges=[np.arange(k+1)*h for k in shape];centres=[(e[:-1]+e[1:])/2 for e in edges]
    vol=np.zeros((3,*shape));vol[1,:,1:-1,1:-1]=h**3;vol[0]=h**3-vol[1];faces=[];fcs=[]
    for d in range(3):
        dims=list(shape);dims[d]+=1;coords=centres.copy();coords[d]=edges[d]
        xyz=np.stack(np.meshgrid(*coords,indexing='ij'),axis=-1);a=np.zeros((3,*dims))
        interior=(xyz[...,1]>h+1e-14)&(xyz[...,1]<(n+1)*h-1e-14)&(xyz[...,2]>h+1e-14)&(xyz[...,2]<(n+1)*h-1e-14)
        a[1,interior]=h*h;a[0]=h*h-a[1];faces.append(a);fcs.append(np.broadcast_to(xyz,(3,*dims,3)).copy())
    def field(p,phase):
        return np.minimum.reduce([p[...,1]-h,(n+1)*h-p[...,1],p[...,2]-h,(n+1)*h-p[...,2]])
    return SimpleNamespace(shape=shape,edges=edges,centres=centres,h=h,volume=vol,faces=faces,face_centroids=fcs,field=field)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--grids',type=int,nargs='+',default=[12,24]);parser.add_argument('--output',type=Path,default=ROOT/'verification/gyroid_pressure_duct_001');args=parser.parse_args()
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2]);proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 5)
    out=args.output;out.mkdir(exist_ok=False);results=[]
    for n in args.grids:
        g=duct(n);folder=out/('n'+str(n));folder.mkdir();b=build(folder/'build',g.shape,advection='donor_cell')
        case=folder/'case';case.mkdir()
        with (case/'grid.dat').open('w') as f:
            f.write(' '.join(str(k+1) for k in g.shape)+'\n');f.write(' '.join(str(e[-1]/.02) for e in g.edges)+'\n')
            for e in g.edges:f.write(' '.join(str(v/.02) for v in e)+'\n')
        stream=StreamGeometry(g,1);op=SurfaceProjection(stream,WATER['rho_kg_m3'],.000025,projection_metric='fluid_cut_test',physical_refinement=True)
        initial,_,_,_=op.project([np.zeros_like(a) for a in stream.areas],.0005)
        native=NativeGyroid(b,case,MU/WATER['rho_kg_m3'])
        def callback(r):print(json.dumps(dict(n=n,iteration=r['iteration'],fraction=r['flow_fraction'],residual=r['nonlinear_residual'])),flush=True)
        try:u,q,p,history,audit=solve(native,op,initial,.0005,callback,krylov_rdiff=1e-5)
        finally:native.call('close')
        bulk=p[:,1:-1,1:-1].mean(axis=(1,2));x=g.centres[0];select=(x>.006)&(x<.018)
        gradient=-float(np.polyfit(x[select],bulk[select],1)[0]);mean_u=.000025/(WATER['rho_kg_m3']*.008**2)
        # Exact rectangular-duct series for a square, truncation below 1e-10.
        odd=np.arange(1,1000,2,dtype=float);factor=1-192/np.pi**5*np.sum(np.tanh(odd*np.pi/2)/odd**5)
        exact=12*MU*mean_u/(.008**2*factor)
        r=dict(n=n,gradient_Pa_m=gradient,exact_gradient_Pa_m=exact,relative_error=abs(gradient/exact-1),
            inlet_constraint_Pa=audit['inlet_constraint_pressure_Pa'],exact_full_drop_Pa=exact*.024,pressure_bulk_Pa=bulk.tolist(),**audit)
        results.append(r);(folder/'result.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='pressure_bulk_Pa'}),flush=True)
    passed=bool(results[-1]['relative_error']<.05 and (len(results)==1 or results[-1]['relative_error']<results[0]['relative_error']))
    (out/'result.json').write_text(json.dumps(dict(passed=passed,cases=results,scope='Physical square-duct pressure-gradient check; not full Gyroid pressure validation'),indent=2))
    if not passed:raise RuntimeError('Physical pressure refinement check failed')


if __name__=='__main__':main()
