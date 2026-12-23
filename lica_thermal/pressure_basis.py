"""Local rank-revealing basis for homogeneous cut-cell mass constraints.

The shifted slab solves locate candidate patches only. The production solve
has no shift. Each patch's original row space is represented by Vt, with the
dual pressure recovered via U / sigma. Original face divergence is checked
independently on every cell after the solve.
"""
import numpy as np
from scipy.sparse import coo_matrix,eye,vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.linalg import svd


def candidate_strength(A,xyz):
    score=np.zeros(A.shape[0])
    for start in range(0,int(xyz[:,0].max())+1,16):
        selected=(xyz[:,0]>=start-5)&(xyz[:,0]<start+21)
        if not selected.any():continue
        R=A[selected];S=R@R.T
        # This regularization is for localization only and is never used in
        # the physical projection, velocity correction or reported pressure.
        probe=splu((S+eye(S.shape[0])*1e-12).tocsc(),permc_spec='MMD_AT_PLUS_A',
                   diag_pivot_thresh=.01,options={'SymmetricMode':True})
        rng=np.random.RandomState(513)
        score[selected]=np.maximum(score[selected],abs(probe.solve(rng.normal(size=(S.shape[0],3)))).max(axis=1))
        del probe
    return score


class LocalMassBasis:
    def __init__(self,A,xyz,rhs,score=None):
        if len(xyz)!=A.shape[0] or len(rhs)!=len(xyz):raise ValueError('Expected one constraint per pressure cell')
        if score is None:score=candidate_strength(A,xyz)
        ids=np.flatnonzero(score>1e5)
        tree=cKDTree(xyz[ids]);link=tree.sparse_distance_matrix(tree,2.1,output_type='coo_matrix')
        count,labels=connected_components(link,directed=False)
        self.blocks=[];self.ambiguous=np.zeros(len(xyz),dtype=bool)
        selected=np.zeros(len(xyz),dtype=bool);records=[];matrices=[]
        for k in range(count):
            rows=ids[labels==k]
            if len(rows)<2 or np.max(score[rows])<1e7:continue
            if len(rows)>350:raise ValueError('Weak pressure patch requires subdivision')
            sub=A[rows];columns=np.unique(sub.indices)
            if np.any(rhs[rows]!=0):raise ValueError('Inhomogeneous pressure patch requires explicit compatibility check')
            M=sub[:,columns].toarray()
            if M.shape[0]>M.shape[1]:raise ValueError('Overspecified local velocity patch')
            U,s,Vt=svd(M,full_matrices=False,lapack_driver='gesvd')
            if s[-1]>1e-3:continue
            cutoff=128*np.finfo(float).eps*s[0]
            rank=int(np.sum(s>cutoff))
            if rank==0 or s[rank-1]<1e-12:raise ValueError('Ambiguous numerical rank of pressure patch')
            if rank<len(rows):
                if np.linalg.norm(U[:,rank:].T@M,ord=np.inf)>2e-12:raise ValueError('Discarded constraint combination is not redundant')
                self.ambiguous[rows]=np.linalg.norm(U[:,rank:],axis=1)>1e-10
            err=float(np.max(abs(M-(U[:,:rank]*s[:rank])@Vt[:rank])))
            if err>2e-13:raise ValueError('Pressure row space not preserved')
            selected[rows]=True
            self.blocks.append((rows,U[:,:rank]/s[:rank]))
            matrices.append(coo_matrix((Vt[:rank].ravel(),(np.repeat(np.arange(rank),len(columns)),np.tile(columns,rank))),shape=(rank,A.shape[1])).tocsr())
            records.append(dict(lower=xyz[rows].min(axis=0).tolist(),upper=xyz[rows].max(axis=0).tolist(),
                rows=len(rows),rank=rank,min_singular_value=float(s[-1]),min_retained=float(s[rank-1]),cutoff=float(cutoff),
                max_reconstruction_error=err))
        self.keep=np.flatnonzero(~selected);self.original_count=len(rhs)
        self.A=vstack([A[self.keep]]+matrices,format='csr');self.A.eliminate_zeros()
        self.audit=dict(pressure_basis='Local SVD of homogeneous mass constraints; unshifted production LU',
            original_rows=len(rhs),independent_rows=self.A.shape[0],redundant_combinations=len(rhs)-self.A.shape[0],
            ambiguous_pressure_cells=int(self.ambiguous.sum()),blocks=records,
            pressure_convention='Minimum scaled dual norm within each redundant block. Ambiguous pressure cells masked. All physical divergence equations checked.')

    def target(self,rhs):
        out=np.zeros(self.A.shape[0]);out[:len(self.keep)]=rhs[self.keep]
        return out

    def expand_dual(self,lam):
        out=np.empty(self.original_count);start=len(self.keep);out[self.keep]=lam[:start]
        for rows,transform in self.blocks:
            end=start+transform.shape[1];out[rows]=transform@lam[start:end];start=end
        return out
