"""Memory-bounded incomplete-LU preconditioned iterative energy solution."""
import inspect,time
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spilu,LinearOperator,lgmres


def isolated_null_equations(matrix,rhs,volumes,phases):
    """Identify only exactly uncoupled 0=0 equations of negligible volume.

    Their temperature is undefined (NaN), never prescribed or interpolated.
    Any nonzero row/column, source, or significant phase volume is rejected.
    """
    matrix.eliminate_zeros();diagonal=matrix.diagonal();null=diagonal==0
    if not np.isfinite(diagonal).all() or np.any(diagonal<0):raise ValueError('Negative/nonfinite thermal diagonal')
    fractions={};ids=np.flatnonzero(null)
    if len(ids):
        column_counts=np.bincount(matrix.indices,minlength=matrix.shape[0])
        if np.any(np.diff(matrix.indptr)[ids]) or np.any(column_counts[ids]) or np.any(rhs[ids]!=0):
            raise ValueError('Zero thermal diagonal has nonzero coupling or source')
        for phase in range(3):
            mask=phases==phase;total=float(volumes[mask].sum());fraction=float(volumes[mask&null].sum()/total) if total else 0.
            if fraction>1e-12:raise ValueError('Isolated thermal volume exceeds roundoff-fragment limit')
            fractions[str(phase)]=fraction
    return ~null,dict(thermal_null_equations=int(len(ids)),thermal_null_phase_volume_fraction=fractions,
        thermal_null_scope='Exact isolated 0=0 rows and columns only, zero source, <=1e-12 of each phase volume; temperature undefined, no artificial thermal link')


def solve_iterative(matrix,rhs,callback=None,fill_factor=8.,drop_tol=1e-4,maxiter=300):
    start=time.monotonic();diagonal=matrix.diagonal()
    if not np.isfinite(diagonal).all() or np.any(diagonal<=0):raise ValueError('Nonpositive thermal diagonal')
    scale=1/np.sqrt(diagonal);S=diags(scale)
    A=(S@matrix@S).tocsc();b=scale*rhs;setup=time.monotonic()
    if callback:callback(dict(linear_stage='ilu_setup',linear_iteration=0))
    ilu=spilu(A,drop_tol=drop_tol,fill_factor=fill_factor,permc_spec='COLAMD',diag_pivot_thresh=0.)
    setup_seconds=time.monotonic()-setup;M=LinearOperator(A.shape,matvec=ilu.solve,dtype=float);history=[]
    norm=max(float(np.max(abs(rhs))),1e-30)
    def notify(y):
        residual=float(np.max(abs(matrix@(scale*y)-rhs))/norm)
        record=dict(linear_stage='lgmres',linear_iteration=len(history),thermal_residual=residual,
            linear_elapsed_s=time.monotonic()-start)
        history.append(record)
        if callback:callback(record)
    options=dict(atol=0.,maxiter=maxiter,M=M,inner_m=50,outer_k=3,callback=notify)
    options['rtol' if 'rtol' in inspect.signature(lgmres).parameters else 'tol']=1e-12
    y,code=lgmres(A,b,**options);answer=scale*y
    residual=float(np.max(abs(matrix@answer-rhs))/norm)
    if code or not np.isfinite(answer).all() or residual>1e-8:
        raise RuntimeError('Iterative thermal solve failed: info=%s true residual=%.4g'%(code,residual))
    return answer,dict(linear_solver='Jacobi-scaled LGMRES + bounded-fill ILU',ilu_fill_factor=fill_factor,
        ilu_drop_tol=drop_tol,ilu_factor_nnz=int(ilu.nnz),ilu_setup_seconds=setup_seconds,
        thermal_matrix_storage_bytes=int(matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes),
        linear_iterations=max(0,len(history)-1),linear_true_residual=residual,linear_history=history)
