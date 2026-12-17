"""Verify spatial inlet/wall scalar profiles independently on all six sides."""
from pathlib import Path
import json,os,sys,time
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.transport import ScalarTransport
from lica_thermal.runner import atomic_json
from verify_scalar_transport import velocity


def direct_step(edges,old,vel,diff,source,loss,dt,values,boundary_diff):
    """Independent dense assembly: each internal face is visited once."""
    shape=old.shape;n=old.size;index=np.arange(n).reshape(shape,order='F')
    widths=[np.diff(e) for e in edges]
    volume=np.prod(np.meshgrid(*widths,indexing='ij'),axis=0)
    matrix=np.diag(((1/dt+loss)*volume).ravel(order='F'))
    rhs=((old/dt+source)*volume).ravel(order='F')
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();face=left.copy()
        left[axis]=slice(None,-1);right[axis]=slice(1,None);face[axis]=slice(1,-1)
        left=tuple(left);right=tuple(right);face=tuple(face)
        reshape=[1]*3;reshape[axis]=shape[axis]
        width=np.broadcast_to(widths[axis].reshape(reshape),shape)
        area=volume/width;g=area[left]/(.5*width[left]/diff[left]+.5*width[right]/diff[right])
        il=index[left].ravel();ir=index[right].ravel();g=g.ravel()
        matrix[il,il]+=g;matrix[ir,ir]+=g;matrix[il,ir]-=g;matrix[ir,il]-=g
        q=(vel[axis][face]*area[left]).ravel()
        adv=q*np.where(q>=0,old[left].ravel(),old[right].ravel())
        rhs[il]-=adv;rhs[ir]+=adv
        for end,sign in ((0,-1),(-1,1)):
            side=2*axis+(sign==1);cell=[slice(None)]*3;cell[axis]=end;cell=tuple(cell)
            ids=index[cell].ravel();area_side=area[cell]
            g=(boundary_diff[side]*area_side/(.5*width[cell])).ravel()
            value=np.broadcast_to(values[side],area_side.shape).ravel()
            matrix[ids,ids]+=g;rhs[ids]+=g*value
            q=(sign*vel[axis][cell]*area_side).ravel()
            rhs[ids]-=q*np.where(q>=0,old[cell].ravel(),value)
    expected=np.linalg.solve(matrix,rhs).reshape(shape,order='F')
    return expected,matrix,rhs


def main():
    import psutil
    p=psutil.Process();p.cpu_affinity(p.cpu_affinity()[:2])
    if os.name=='nt':p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    solver=ScalarTransport();tests=[];start=time.perf_counter()
    def check(name,passed,**details):
        row={'test':name,'passed':bool(passed),**details};tests.append(row);print(json.dumps(row),flush=True)
    edges=[np.array([0,.05,.19,.4,.68,1]),np.array([0,.11,.35,.71,1]),np.array([0,.21,.58,1])]
    shape=tuple(len(e)-1 for e in edges);rng=np.random.default_rng(961)
    old=1+rng.random(shape);diff=.03+.04*rng.random(shape)
    source=.2+.2*rng.random(shape);loss=.1+.3*rng.random(shape)
    values=[];bdiff=[]
    for side in range(6):
        dims=tuple(s for axis,s in enumerate(shape) if axis!=side//2)
        a,b=np.indices(dims);values.append(1+side*.2+.03*a+.05*b)
        bdiff.append(.01+.001*side+.002*a+.003*b)
    vel=velocity(shape,(.2,-.11,.07));dt=.03
    got,meta=solver.step(edges,old,vel,diff,source,loss,dt,bc_kind=(1,)*6,bc_value=values,bc_diff=bdiff,tolerance=1e-12)
    expected,matrix,rhs=direct_step(edges,old,vel,diff,source,loss,dt,values,bdiff)
    error=float(abs(got-expected).max());balance=float(abs((matrix@got.ravel(order='F')-rhs).sum())/max(abs(rhs).sum(),1e-30))
    check('all_six_spatial_sides_vs_independent_dense_assembly',error<1e-10 and balance<1e-12,max_error=error,global_normalized_balance_defect=balance)
    const_values=[1,2,3,4,5,6];const_diff=[.03,.04,.05,.06,.07,.08]
    one,_=solver.step(edges,old,vel,diff,source,loss,dt,bc_kind=(1,)*6,bc_value=const_values,bc_diff=const_diff)
    full=[np.full(v.shape,c) for v,c in zip(values,const_values)]
    full_diff=[np.full(v.shape,c) for v,c in zip(values,const_diff)]
    two,_=solver.step(edges,old,vel,diff,source,loss,dt,bc_kind=(1,)*6,bc_value=full,bc_diff=full_diff)
    check('legacy_constant_ABI_equals_profile_API',np.array_equal(one,two),max_difference=float(abs(one-two).max()))
    errors=[]
    for axis in range(3):
        for sign in (-1,1):
            side=2*axis+(sign==-1);speeds=[0.,0.,0.];speeds[axis]=sign*.2
            kinds=[0]*6;kinds[side]=1;inlet=[0.]*6;inlet[side]=values[side]
            got,_=solver.step(edges,np.zeros(shape),velocity(shape,speeds),1e-20,0.,0.,dt,bc_kind=kinds,bc_value=inlet)
            expected=np.zeros(shape);at=[slice(None)]*3;at[axis]=0 if sign==1 else -1
            width=np.diff(edges[axis])[0 if sign==1 else -1]
            expected[tuple(at)]=dt*.2/width*values[side]
            errors.append(float(abs(got-expected).max()))
    check('spatial_advective_inlet_front_all_axes_and_reverse_flow',max(errors)<1e-12,max_errors_by_axis_and_direction=errors)
    def rejected(**change):
        args=dict(edges=edges,field=old,velocities=vel,diffusivity=diff,source=source,loss=loss,dt=dt,bc_kind=(1,)*6,bc_value=values,bc_diff=bdiff)
        args.update(change);saved=old.copy()
        try:solver.step(**args)
        except (ValueError,RuntimeError):return bool(np.array_equal(old,saved))
        return False
    missing=[1]*6;missing[3]=0
    check('reverse_flow_without_inlet_boundary_rejected',rejected(bc_kind=missing))
    wrong=values.copy();wrong[2]=np.zeros((shape[2],shape[0]))
    check('transposed_boundary_plane_rejected',rejected(bc_value=wrong))
    negative=[v.copy() for v in bdiff];negative[4][1,2]=-1
    check('negative_local_boundary_diffusivity_rejected',rejected(bc_diff=negative))
    invalid=[v.copy() for v in values];invalid[5][2,1]=np.nan
    check('nonfinite_local_boundary_value_rejected',rejected(bc_value=invalid))
    check('nonfinite_time_step_rejected',rejected(dt=float('nan')))
    report={'passed':all(t['passed'] for t in tests),'tests':tests,'elapsed_s':time.perf_counter()-start,
        'scope':'Native scalar boundary transport only. Velocity fields here are prescribed; coupled inlet/outlet momentum and pressure validation remains pending.'}
    atomic_json(ROOT/'verification/scalar_boundaries.json',report)
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
