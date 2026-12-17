"""Replay a native open-channel pressure failure against independent sparse LU.

OPFAIL01 stores the channel's fixed-normal-velocity inlet/walls, pressure outlet,
and periodic-z provisional field. This is a numerical kernel test, not a flow run.
"""
from pathlib import Path
import argparse, hashlib, json, os, struct, sys, time
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from lica_thermal.projection import PressureProjection
from lica_thermal.runner import atomic_json


def read_failure(path):
    data=path.read_bytes()
    if data[:8]!=b'OPFAIL01':raise ValueError('Unknown failure dump')
    nx,ny,nz,pass_index,info,iterations=struct.unpack_from('<6q',data,8)
    if min(nx,ny,nz)<1:raise ValueError('Invalid mesh')
    a=np.frombuffer(data,dtype='<f8',offset=56);dt,rho,relative=a[:3];offset=3;edges=[]
    for n in (nx,ny,nz):edges.append(a[offset:offset+n+1]);offset+=n+1
    velocities=[]
    for shape in ((nx+1,ny,nz),(nx,ny+1,nz),(nx,ny,nz+1)):
        n=int(np.prod(shape));velocities.append(a[offset:offset+n].reshape(shape,order='F'));offset+=n
    if offset!=len(a) or not np.isfinite(a).all():raise ValueError('Incomplete or nonfinite dump')
    return edges,velocities,float(dt),float(rho),dict(pass_index=pass_index,info=info,iterations=iterations,relative_residual=float(relative))


def independent_pressure(edges,vel,dt,rho):
    shape=tuple(len(e)-1 for e in edges);n=int(np.prod(shape));ids=np.arange(n).reshape(shape,order='F')
    widths=[np.diff(e) for e in edges];hs=np.meshgrid(*widths,indexing='ij');volume=hs[0]*hs[1]*hs[2]
    div=np.zeros(shape);lefts=[];rights=[];weights=[];boundary=np.zeros(shape)
    for axis in range(3):
        area=hs[(axis+1)%3]*hs[(axis+2)%3];div+=np.diff(vel[axis],axis=axis)/hs[axis]
        low=[slice(None)]*3;high=low.copy();low[axis]=slice(None,-1);high[axis]=slice(1,None)
        low=tuple(low);high=tuple(high)
        lefts.append(ids[low].ravel());rights.append(ids[high].ravel())
        weights.append((area[low]/(.5*(hs[axis][low]+hs[axis][high]))).ravel())
        if axis==2:
            lefts.append(ids[:,:,-1].ravel());rights.append(ids[:,:,0].ravel())
            weights.append((area[:,:,-1]/(.5*(hs[axis][:,:,-1]+hs[axis][:,:,0]))).ravel())
        if axis==0:boundary[-1,:,:]=area[-1,:,:]/(.5*hs[axis][-1,:,:])
    il=np.concatenate(lefts);ir=np.concatenate(rights);g=np.concatenate(weights);ix=np.arange(n)
    diagonal=boundary.ravel(order='F');rhs=(-rho/dt*div*volume).ravel(order='F')
    matrix=coo_matrix((np.r_[g,g,-g,-g,diagonal],
                      (np.r_[il,ir,il,ir,ix],np.r_[il,ir,ir,il,ix])),shape=(n,n)).tocsc()
    answer=spsolve(matrix,rhs)
    actual=diagonal*answer;flux=g*(answer[il]-answer[ir]);np.add.at(actual,il,flux);np.add.at(actual,ir,-flux)
    return answer.reshape(shape,order='F'),float(np.linalg.norm(rhs-actual)/np.linalg.norm(rhs))


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--failure',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    edges,vel,dt,rho,old=read_failure(a.failure);expected,direct_residual=independent_pressure(edges,vel,dt,rho)
    start=time.perf_counter();corrected,pressure,meta=PressureProjection().project(edges,vel,dt,rho,periodic=(0,0,1),bc_kind=(0,1,0,0,0,0),tolerance=1e-11,maxiter=20000)
    elapsed=time.perf_counter()-start
    error=float(np.sqrt(np.mean((pressure-expected)**2))/max(np.sqrt(np.mean(expected**2)),1e-30))
    inflow=sum((corrected[0][0]*np.diff(edges[1])[:,None]*np.diff(edges[2])[None,:]).ravel())
    flux_error=abs(meta['net_volume_flux_after_m3_s'])/max(abs(inflow),1e-30)
    report=dict(passed=bool(meta['linear_residual']<2e-10 and meta['max_divergence_after_1_s']<1e-7 and flux_error<1e-8 and error<1e-6),
        previous_failure=old,shape=list(pressure.shape),elapsed_s=elapsed,pressure_RMS_relative_to_independent_LU=error,
        independent_LU_true_relative_residual=direct_residual,relative_flux_defect=float(flux_error),
        pressure_max_Pa=float(abs(pressure).max()),failure_sha256=hashlib.sha256(a.failure.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'src/pressure_projection.f90').read_bytes()).hexdigest(),**meta,
        scope='Actual failed native provisional velocity replay; independent face-once sparse assembly/LU. Public pressure is rounded to double after the high-precision correction gradients. Not steady SST validation.')
    atomic_json(a.output,report);print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
