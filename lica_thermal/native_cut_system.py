"""Read the actual native trial equations and form their physical joint solve.

No reconstructed particle/body forcing, independent flow field or rescaled
aperture is substituted for the exported native equations.
"""
from pathlib import Path
import struct, time
import numpy as np
from scipy.sparse import coo_matrix, vstack
from .constraint_projection import project_constraints


class NativeCutSystem:
    def __init__(self, case, edges, *, expected_time_s, expected_dt_s, expected_density):
        case=Path(case);raw=(case/'cut_native_constraints.bin').read_bytes()
        if raw[:8]!=b'FANCNST1':raise ValueError('Native constraint ABI differs')
        nx,ny,nz,nrows,nnz=struct.unpack_from('<5q',raw,8);self.shape=(nx,ny,nz)
        self.time_s,self.dt=struct.unpack_from('<2d',raw,48)
        if abs(self.time_s-expected_time_s)>1e-12 or abs(self.dt-expected_dt_s)>1e-14:
            raise ValueError('Native trial and coupled physical clocks differ')
        edges=[np.asarray(e,dtype=float) for e in edges]
        if tuple(len(e)-1 for e in edges)!=self.shape:raise ValueError('Native grid shape differs')
        self.face_shapes=[]
        for d in range(3):dims=list(self.shape);dims[d]+=1;self.face_shapes.append(tuple(dims))
        self.sizes=[int(np.prod(s)) for s in self.face_shapes];ndof=sum(self.sizes);offset=64
        def take(dtype,count):
            nonlocal offset
            q=np.frombuffer(raw,dtype=dtype,count=count,offset=offset).copy()
            offset+=np.dtype(dtype).itemsize*count;return q
        rows=take('<i8',nnz);cols=take('<i8',nnz);values=take('<f8',nnz);self.body_target=take('<f8',nrows)
        self.body_locations=take('<i8',4*nrows).reshape((4,nrows),order='F')
        self.predictor=take('<f8',ndof);self.native_forced=take('<f8',ndof)
        if offset!=len(raw):raise ValueError('Native IBM byte count differs')
        self.body=coo_matrix((values,(rows,cols)),shape=(nrows,ndof)).tocsr();self.body.eliminate_zeros()
        raw=(case/'cut_mass_operator.bin').read_bytes();offset=48
        if raw[:8]!=b'FANMAT01' or struct.unpack_from('<3q',raw,8)!=self.shape:raise ValueError('Native mass ABI differs')
        if struct.unpack_from('<2d',raw,32)!=(self.time_s,self.dt):raise ValueError('Mass and IBM exports are from different trials')
        nc=int(np.prod(self.shape));ao,an,ro,rn=[take('<f8',nc).reshape(self.shape,order='F') for _ in range(4)]
        if np.shape(expected_density)!=self.shape or not np.array_equal(rn,expected_density):
            # Conversion to/from reference units is allowed its arithmetic ulp,
            # but a previous density trial must never be silently reused.
            if np.shape(expected_density)!=self.shape or np.max(abs(rn-expected_density))>2e-15:raise ValueError('Stale native density export')
        self.rho_faces=[take('<f8',n).reshape(s,order='F') for n,s in zip(self.sizes,self.face_shapes)]
        self.beta=[take('<f8',n).reshape(s,order='F') for n,s in zip(self.sizes,self.face_shapes)]
        self.offset=[take('<f8',n).reshape(s,order='F') for n,s in zip(self.sizes,self.face_shapes)]
        if offset!=len(raw):raise ValueError('Native mass byte count differs')
        widths=[np.diff(e) for e in edges]
        self.volume=widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:]
        ids=np.arange(nc).reshape(self.shape,order='F');rows=[];cols=[];values=[]
        constant=np.zeros(self.shape);active=ao+an>0;begin=0;mobility=[]
        for d,(rho,beta,off,dims) in enumerate(zip(self.rho_faces,self.beta,self.offset,self.face_shapes)):
            spans=widths.copy();spans[d]=np.ones(dims[d]);area=spans[0][:,None,None]*spans[1][None,:,None]*spans[2][None,None,:]
            coefficient=rho*beta*area;face_ids=np.arange(begin,begin+self.sizes[d]).reshape(dims,order='F');begin+=self.sizes[d]
            selections=[]
            for section,sign in [(slice(None,-1),-1.),(slice(1,None),1.)]:
                sl=[slice(None)]*3;sl[d]=section;sl=tuple(sl);selections.append(sl)
                rows.append(ids.ravel(order='F'));cols.append(face_ids[sl].ravel(order='F'));values.append(sign*coefficient[sl].ravel(order='F'))
            constant+=np.diff(rho*off*area,axis=d);active|=beta[selections[0]]+beta[selections[1]]>0
            distance=np.r_[widths[d][0]/2,(widths[d][:-1]+widths[d][1:])/2,widths[d][-1]/2];ds=[1,1,1];ds[d]=len(distance)
            mobility.append((self.dt/(rho*rho*np.where(beta>0,beta,1.)*area*distance.reshape(ds))).ravel(order='F'))
        self.active=active.ravel(order='F')
        mass=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(nc,ndof)).tocsr();mass.eliminate_zeros()
        self.mass=mass[self.active];self.mass_target=(-((an*rn-ao*ro)*self.volume/self.dt+constant)).ravel(order='F')[self.active]
        self.matrix=vstack([self.body,self.mass],format='csr');self.target=np.r_[self.body_target,self.mass_target];self.mobility=np.concatenate(mobility)

    def solve(self, *, maxiter=20000):
        started=time.monotonic()
        velocity,dual,stats=project_constraints(self.matrix,self.target,self.predictor,self.mobility,maxiter=maxiter)
        ibm=self.body@velocity-self.body_target;mass=self.mass@velocity-self.mass_target
        body_error=float(np.max(abs(ibm)));mass_error=float(np.max(abs(mass)/self.volume.ravel(order='F')[self.active]))
        pressure=np.zeros(np.prod(self.shape));pressure[self.active]=dual[self.body.shape[0]:]
        stats.update(max_IBM_residual_m_s=body_error,max_mass_residual_kg_m3_s=mass_error,
            max_pressure_correction_Pa=float(np.max(abs(pressure))),elapsed_s=time.monotonic()-started,
            min_positive_aperture=float(min(np.min(q[q>0]) for q in self.beta)))
        if body_error>1e-6 or mass_error>1e-5 or stats['max_stationarity_residual']>1e-9:
            raise RuntimeError(f'Joint physical mass/IBM/momentum check failed: {stats}')
        faces=[];begin=0
        for n,s in zip(self.sizes,self.face_shapes):faces.append(velocity[begin:begin+n].reshape(s,order='F'));begin+=n
        # These are algebraic reaction multipliers, not a calibrated physical
        # rotor-force integral. Preserve them for a later consistent force audit.
        return faces,pressure.reshape(self.shape,order='F'),dual[:self.body.shape[0]],stats
