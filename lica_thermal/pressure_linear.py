"""Bounded-storage AMG-preconditioned CG for the symmetric pressure system.

The fine operator is the unchanged scaled constraint Gram matrix. No diagonal
regularization, dropped constraints, or artificial compressibility is added.
"""
import os,sys,time,inspect
import numpy as np
from scipy.sparse.linalg import cg


class AMGPressure:
    def __init__(self,A,scale):
        path=os.environ.get('GYROID_PYAMG_PATH')
        if path and path not in sys.path:sys.path.insert(0,path)
        import pyamg
        start=time.monotonic();self.matrix=(A@A.T).tocsr();self.matrix.eliminate_zeros()
        # Constant physical pressure maps to the inverse row scaling in the
        # normalized multiplier coordinates. The last DOF is inlet forcing.
        candidate=np.r_[1/scale[:-1],0.][:,None];candidate/=np.linalg.norm(candidate)
        state=np.random.get_state();np.random.seed(724)
        try:
            self.hierarchy=pyamg.smoothed_aggregation_solver(self.matrix,B=candidate,symmetry='symmetric',
                presmoother=('gauss_seidel',{'sweep':'symmetric'}),postsmoother=('gauss_seidel',{'sweep':'symmetric'}),
                coarse_solver='cholesky',max_coarse=48,max_levels=12,keep=False)
        finally:np.random.set_state(state)
        self.preconditioner=self.hierarchy.aspreconditioner(cycle='V')
        self.iterations=0;self.last_iterations=0;self.calls=0;self.last_residual=0.
        self.previous_rhs=None;self.previous_solution=None
        storage=0
        for level in self.hierarchy.levels:
            for name in ('A','P','R'):
                matrix=getattr(level,name,None)
                if matrix is not None:storage+=matrix.data.nbytes+matrix.indices.nbytes+matrix.indptr.nbytes
        self.audit=dict(pressure_solver='PCG + symmetric smoothed-aggregation AMG',pyamg_version=pyamg.__version__,
            pressure_matrix_nnz=int(self.matrix.nnz),amg_levels=len(self.hierarchy.levels),
            amg_operator_complexity=float(self.hierarchy.operator_complexity()),amg_sparse_storage_bytes=storage,
            pressure_setup_seconds=time.monotonic()-start,pressure_regularization=0.,pressure_relative_tolerance=1e-11,
            amg_coarse_size=int(self.hierarchy.levels[-1].A.shape[0]))

    def solve(self,rhs):
        count=[0]
        def record(x):count[0]+=1
        options=dict(M=self.preconditioner,atol=0.,maxiter=4000,callback=record)
        options['rtol' if 'rtol' in inspect.signature(cg).parameters else 'tol']=1e-11
        if self.previous_rhs is not None:
            denominator=float(self.previous_rhs@self.previous_rhs)
            if denominator>1e-60:options['x0']=self.previous_solution*float(rhs@self.previous_rhs)/denominator
        answer,info=cg(self.matrix,rhs,**options)
        norm=max(float(np.linalg.norm(rhs)),1e-30)
        residual=float(np.linalg.norm(self.matrix@answer-rhs)/norm)
        self.calls+=1;self.iterations+=count[0];self.last_iterations=count[0];self.last_residual=residual
        if info or not np.isfinite(answer).all() or residual>2e-10:
            raise RuntimeError('Pressure PCG failed: info=%s true relative residual=%.5g iterations=%s'%(info,residual,count[0]))
        self.previous_rhs=rhs.copy();self.previous_solution=answer.copy()
        return answer
