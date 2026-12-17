"""Reuse one sparse factorization as a checked preconditioner inside a time step."""
import numpy as np
from scipy.sparse.linalg import splu,gmres,LinearOperator


class ReusedSparseSolve:
    def __init__(self):
        self.factor=None;self.shape=None;self.calls=0;self.factorizations=0;self.krylov_iterations=0

    def __call__(self,matrix,rhs):
        self.calls+=1
        if self.factor is None or self.shape!=matrix.shape:
            self.factor=splu(matrix.tocsc());self.shape=matrix.shape;self.factorizations+=1
            return self.factor.solve(rhs)
        count=0
        def iteration(_):
            nonlocal count
            count+=1
        precondition=LinearOperator(matrix.shape,matvec=self.factor.solve,dtype=float)
        solution,info=gmres(matrix,rhs,M=precondition,rtol=2e-14,atol=0.,restart=30,maxiter=4,callback=iteration,callback_type='pr_norm')
        self.krylov_iterations+=count
        residual=np.linalg.norm(matrix@solution-rhs)
        if info!=0 or residual>5e-14*max(np.linalg.norm(rhs),1e-300):
            # Refactor the ACTUAL current matrix; never relax the solve or
            # accept the old matrix as if coefficients had remained fixed.
            self.factor=splu(matrix.tocsc());self.shape=matrix.shape;self.factorizations+=1
            solution=self.factor.solve(rhs)
        return solution

    def statistics(self):return dict(calls=self.calls,factorizations=self.factorizations,krylov_iterations=self.krylov_iterations)
