"""Bounded portability, thermal null-equation and iterative algebra checks."""
from pathlib import Path
import sys,os,json
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import spsolve
from lica_thermal.resources import select_cpu_affinity
from lica_thermal.thermal_linear import isolated_null_equations,solve_iterative
checks=[]
def check(name,ok):
    assert ok,name;checks.append({'test':name,'passed':True})
def rejected(fn):
    try:fn()
    except ValueError:return True
    return False
check('eight_core_windows_fallback',select_cpu_affinity(range(8),2,windows=True)==[0,1])
check('existing_windows_reserved_core_preference',select_cpu_affinity(range(32),2,windows=True)==[16,17])
check('scheduler_affinity_respected',select_cpu_affinity([8,10,12],2)==[8,10])
check('explicit_cpu_ids',select_cpu_affinity(range(32),2,'20,22')==[20,22])
check('reject_outside_allocation',rejected(lambda:select_cpu_affinity([0,1],2,'1,2')))
check('reject_duplicate_cpu_ids',rejected(lambda:select_cpu_affinity(range(4),2,'1,1')))
A=diags([1.,0.]).tocsr();vol=np.array([1.,1e-20]);ph=np.array([0,0]);keep,report=isolated_null_equations(A,np.zeros(2),vol,ph)
check('negligible_isolated_null',keep.tolist()==[True,False] and report['thermal_null_equations']==1)
check('reject_nonzero_null_source',rejected(lambda:isolated_null_equations(A,np.array([0.,1.]),vol,ph)))
check('reject_significant_null_volume',rejected(lambda:isolated_null_equations(A,np.zeros(2),np.array([1.,.1]),ph)))
check('reject_coupled_zero_diagonal',rejected(lambda:isolated_null_equations(csr_matrix([[1.,1.],[0.,0.]]),np.zeros(2),vol,ph)))
check('reject_negative_thermal_diagonal',rejected(lambda:isolated_null_equations(diags([1.,-1.]).tocsr(),np.zeros(2),vol,ph)))
# Nonsymmetric convection-diffusion-like operator, checked against direct LU.
n=100;matrix=diags([-np.ones(n-1)*1.4,np.ones(n)*3.,-np.ones(n-1)*.6],[-1,0,1]).tocsr();rhs=np.linspace(0,1,n)
answer,info=solve_iterative(matrix,rhs);error=float(np.max(abs(answer-spsolve(matrix,rhs))))
check('iterative_direct_linear_equivalence',error<1e-9 and info['linear_true_residual']<1e-8)
folder=ROOT/'verification';folder.mkdir(exist_ok=True);receipt={'passed':True,'checks':checks,'direct_max_difference':error,'scope':'Publication portability and algebra regression; not turbulence or full CFD validation'}
(folder/'publication_components.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
