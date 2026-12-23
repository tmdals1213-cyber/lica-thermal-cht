"""Opt-in parallel direct LU or SPD Cholesky; keeps the same matrix and physical guards.
SuperLU stays the default. PyPardiso/oneMKL is an optional local dependency.
"""
import ctypes,os,time
import numpy as np
from scipy.sparse.linalg import splu
from scipy.sparse import triu
class PardisoFactor:
    def __init__(self,matrix,threads,matrix_type=11):
        from pypardiso import PyPardisoSolver
        if threads<1:raise ValueError('Positive direct-solver thread count required')
        self.matrix=matrix.tocsr().astype(np.float64);self.matrix.sort_indices();self.matrix.eliminate_zeros()
        if matrix_type==2:
            if (self.matrix-self.matrix.T).nnz:raise ValueError('Cholesky backend requires an exactly symmetric matrix')
            self.matrix=triu(self.matrix,format='csr')
        self.solver=PyPardisoSolver(mtype=matrix_type)
        lib=self.solver.libmkl;lib.MKL_Set_Num_Threads.argtypes=[ctypes.c_int];lib.MKL_Set_Num_Threads.restype=None
        lib.MKL_Set_Dynamic.argtypes=[ctypes.c_int];lib.MKL_Set_Dynamic.restype=None
        lib.MKL_Get_Max_Threads.argtypes=[];lib.MKL_Get_Max_Threads.restype=ctypes.c_int
        lib.MKL_Set_Dynamic(0);lib.MKL_Set_Num_Threads(threads)
        self.threads=lib.MKL_Get_Max_Threads()
        if self.threads!=threads:raise RuntimeError('MKL thread allocation differs')
        # One-based wrapper indices: report nnz, check matrix, parallel solve.
        self.solver.set_iparm(18,-1);self.solver.set_iparm(27,1);self.solver.set_iparm(25,2)
        self.solver.factorize(self.matrix);self.nnz=int(self.solver.get_iparm(18))
        self.calls=0;self.solve_seconds=0.
        self.audit=dict(direct_backend=('oneMKL PARDISO Cholesky' if matrix_type==2 else 'oneMKL PARDISO LU'),requested_threads=threads,mkl_max_threads=self.threads,nnz=self.nnz,matrix_type=matrix_type,physical_equations_unchanged=True)
    def solve(self,rhs):
        start=time.monotonic();answer=self.solver.solve(self.matrix,np.asarray(rhs,dtype=np.float64));self.calls+=1;self.solve_seconds+=time.monotonic()-start
        if not np.isfinite(answer).all():raise FloatingPointError('Nonfinite direct solve')
        return answer
    def close(self):self.solver.free_memory(everything=True)
def factorize(matrix,backend='superlu',threads=None,**options):
    if backend=='superlu':return splu(matrix.tocsc(),**options)
    if backend in ('pardiso','pardiso_spd'):return PardisoFactor(matrix,int(threads if threads is not None else os.environ.get('OMP_NUM_THREADS','1')),2 if backend=='pardiso_spd' else 11)
    raise ValueError('Unknown direct backend: '+backend)
