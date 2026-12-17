"""Surface-intercept ghost IBM and conservative aperture mass projection.

LICA supplies the momentum predictor on its original staggered grid. Ghost
values are eliminated using linear zero-wall interpolation at intersections
of the represented surface. Partial-face flux uses centroid interpolation.
Pressure projects that SAME flux operator; no leak-balancing source is added.
"""
import time,hashlib
import numpy as np
from scipy.sparse import coo_matrix,diags,vstack
from scipy.sparse.linalg import splu,lsmr
from scipy.spatial import cKDTree


class StreamGeometry:
    def __init__(self,g,phase):
        self.parent=g;self.phase=phase;self.reflect=phase==2
        self.shape=g.shape;self.edges=g.edges;self.centres=g.centres;self.h=g.h
        self.volume=g.volume[phase][::-1].copy() if self.reflect else g.volume[phase].copy()
        self.areas=[];self.face_centres=[]
        for area,centroid in zip(g.faces,g.face_centroids):
            a=area[phase].copy();c=centroid[phase].copy()
            if self.reflect:a=a[::-1].copy();c=c[::-1].copy();c[...,0]=g.edges[0][-1]-c[...,0]
            self.areas.append(a);self.face_centres.append(c)
    def field(self,p):
        q=np.asarray(p).copy()
        if self.reflect:q[...,0]=self.edges[0][-1]-q[...,0]
        return self.parent.field(q,self.phase)


class SurfaceProjection:
    def __init__(self,g,rho,mass_flow,pressure_solver='direct'):
        if pressure_solver not in ('direct','amg_cg'):raise ValueError('Unsupported pressure solver')
        self.pressure_solver=pressure_solver;self.iterative=None
        self.g=g;self.rho=rho;self.shapes=[a.shape for a in g.areas]
        self.sizes=[a.size for a in g.areas];self.offset=np.r_[0,np.cumsum(self.sizes)]
        self.ndof=int(self.offset[-1]);points=[];free=[];inlet=[];coordinates=[]
        for d,shape in enumerate(self.shapes):
            c=g.centres.copy();c[d]=g.edges[d];coordinates.append(c)
            p=np.stack(np.meshgrid(*c,indexing='ij'),axis=-1).reshape(-1,3,order='F')
            fluid=g.field(p)>g.h*1e-10
            # A total mass-flow condition leaves the inlet profile to the
            # coupled momentum/pressure solution instead of prescribing a
            # centre-node profile incompatible with partial inlet apertures.
            prescribed=np.zeros(len(p),dtype=bool)
            points.append(p);free.append(fluid&~prescribed);inlet.append(prescribed)
        self.free=np.flatnonzero(np.concatenate(free));nfree=len(self.free)
        local=np.full(self.ndof,-1,dtype=int);local[self.free]=np.arange(nfree)
        rows=[self.free];cols=[np.arange(nfree)];values=[np.ones(nfree)]
        constant=np.zeros(self.ndof);ratios=[];ghost_rows=[];ghost_targets=[];ghost_coefs=[];surface_points=[]
        for d,p in enumerate(points):
            off=self.offset[d];fluid=free[d]|inlet[d];fluid_ids=np.flatnonzero(fluid)
            if not len(fluid_ids):raise ValueError('No resolved velocity points')
            tree=cKDTree(p[fluid]);solid=np.flatnonzero(~fluid)
            distance,_=tree.query(p[solid],k=1)
            # All neighboring RHS/ADI stencil entries are covered by this band.
            band=solid[distance<1.51*g.h]
            if len(band):
                # A regular lattice has many exactly equidistant neighbours.
                # KD-tree tie order differs between SciPy/platform versions;
                # it must not select a different physical ghost stencil.
                # Include the entire outer distance shell, then sort using
                # INTEGER lattice distance and global point ID as the tie key.
                k=min(64,len(fluid_ids));distance_k,_=tree.query(p[band],k=k)
                distance_k=np.asarray(distance_k).reshape(len(band),k)
                shells=tree.query_ball_point(p[band],distance_k[:,-1]*(1+1e-10))
                neighbors=np.empty((len(band),k),dtype=int)
                for row,candidates in enumerate(shells):
                    candidates=np.asarray(candidates,dtype=int)
                    lattice=np.rint((p[fluid_ids[candidates]]-p[band[row]])/g.h).astype(np.int64)
                    order=np.lexsort((fluid_ids[candidates],np.sum(lattice*lattice,axis=1)))
                    neighbors[row]=candidates[order[:k]]
                chosen=np.full(len(band),-1,dtype=int);ratio=np.zeros(len(band));hit=np.zeros((len(band),3))
                best_ratio=np.full(len(band),np.inf);best_target=chosen.copy();best_hit=hit.copy()
                for candidate in range(neighbors.shape[1]):
                    active=np.flatnonzero(chosen<0)
                    if not len(active):break
                    pp=p[band[active]];qq=p[fluid_ids[neighbors[active,candidate]]]
                    lo=np.zeros(len(active));hi=np.ones(len(active))
                    for _ in range(38):
                        mid=(lo+hi)/2;inside=g.field(pp+mid[:,None]*(qq-pp))>0
                        hi=np.where(inside,mid,hi);lo=np.where(inside,lo,mid)
                    t=(lo+hi)/2;rr=t/np.maximum(1-t,1e-30)
                    # Samples must remain in the same fluid segment after crossing.
                    clear=np.ones(len(active),dtype=bool)
                    for fraction in (.15,.4,.7):
                        clear&=g.field(pp+(t+(1-t)*fraction)[:,None]*(qq-pp))>0
                    improve=clear&(rr<best_ratio[active]);b=active[improve]
                    best_ratio[b]=rr[improve];best_target[b]=fluid_ids[neighbors[b,candidate]]
                    best_hit[b]=pp[improve]+t[improve,None]*(qq[improve]-pp[improve])
                    good=(rr<2.5)&clear
                    a=active[good];chosen[a]=fluid_ids[neighbors[a,candidate]];ratio[a]=rr[good];hit[a]=pp[good]+t[good,None]*(qq[good]-pp[good])
                fallback=(chosen<0)&(best_ratio<16)
                chosen[fallback]=best_target[fallback];ratio[fallback]=best_ratio[fallback];hit[fallback]=best_hit[fallback]
                if np.any(chosen<0):raise ValueError(f'{np.sum(chosen<0)} ghost points lack a resolved fluid interpolation stencil: component {d}, points {p[band[chosen<0]][:4]}')
                target=chosen+off;source=band+off;is_free=local[target]>=0
                rows.append(source[is_free]);cols.append(local[target[is_free]]);values.append(-ratio[is_free])
                constant[source[~is_free]]=-ratio[~is_free] # multiplied by inlet U below
                ratios.extend(ratio.tolist());ghost_rows.extend(source.tolist());ghost_targets.extend(target.tolist());ghost_coefs.extend(ratio.tolist());surface_points.extend(hit.tolist())
            constant[np.flatnonzero(inlet[d])+off]=1.
        self.E=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(self.ndof,nfree)).tocsr()
        # Face averages evaluated at the actual fluid aperture centroid. Exact
        # for linear velocities; higher-order face quadrature is not claimed.
        gr=[];gc=[];gv=[]
        for d,(area,centroid,c) in enumerate(zip(g.areas,g.face_centres,coordinates)):
            ix=np.flatnonzero(area.ravel(order='F')>0);p=centroid.reshape(-1,3,order='F')[ix]
            indices=[];fraction=[]
            for axis in range(3):
                i=np.clip(np.searchsorted(c[axis],p[:,axis],side='right')-1,0,len(c[axis])-2)
                t=(p[:,axis]-c[axis][i])/(c[axis][i+1]-c[axis][i]);indices.append(i);fraction.append(t)
            for bits in np.ndindex(2,2,2):
                index=tuple(i+b for i,b in zip(indices,bits));w=np.prod([t if b else 1-t for t,b in zip(fraction,bits)],axis=0)
                keep=abs(w)>1e-15;gr.append(ix[keep]+self.offset[d]);gc.append(np.ravel_multi_index(index,self.shapes[d],order='F')[keep]+self.offset[d]);gv.append(w[keep])
        self.G=coo_matrix((np.concatenate(gv),(np.concatenate(gr),np.concatenate(gc))),shape=(self.ndof,self.ndof)).tocsr()
        aperture=np.concatenate([a.ravel(order='F') for a in g.areas]);self.F=diags(aperture)@self.G
        inlet_area=float(g.areas[0][0].sum())
        if inlet_area<=0:raise ValueError('Nonpositive inlet aperture integral')
        self.inlet_speed=mass_flow/(rho*inlet_area);self.constant=constant*self.inlet_speed
        inlet_rows=np.arange(self.sizes[0]).reshape(self.shapes[0],order='F')[0].ravel()
        self.flux_constant=np.zeros(self.ndof)
        self.ghost_rows=np.array(ghost_rows);self.ghost_targets=np.array(ghost_targets);self.ghost_coefs=np.array(ghost_coefs)
        self.surface_points=np.asarray(surface_points)
        ids=np.arange(np.prod(g.shape)).reshape(g.shape,order='F');dr=[];dc=[];dv=[]
        for d,shape in enumerate(self.shapes):
            face_ids=np.arange(self.offset[d],self.offset[d+1]).reshape(shape,order='F')
            for selection,sign in [(slice(None,-1),-1),(slice(1,None),1)]:
                sl=[slice(None)]*3;sl[d]=selection;dr.append(ids.ravel(order='F'));dc.append(face_ids[tuple(sl)].ravel(order='F'));dv.append(np.full(ids.size,sign))
        self.D=coo_matrix((np.concatenate(dv),(np.concatenate(dr),np.concatenate(dc))),shape=(ids.size,self.ndof)).tocsr()
        active=g.volume.ravel(order='F')>0;self.active=active
        mass=(self.D@self.F@self.E)[active].tocsr()
        inlet_operator=coo_matrix(np.asarray((self.F@self.E)[inlet_rows].sum(axis=0)))
        self.B=vstack([mass,inlet_operator],format='csr');self.B.eliminate_zeros()
        self.target=np.r_[-(self.D@(self.F@self.constant+self.flux_constant))[active],mass_flow/rho]
        self.mass_flow=mass_flow
        # Eliminate the ghost equations in the FULL native face kinetic metric.
        # Ignoring ghost entries and projecting only free predictor values is
        # not the joint constrained momentum problem and can amplify energy.
        # Each current E row has one coefficient, so E^T E is exactly diagonal.
        self.inverse_metric=1/np.asarray(self.E.multiply(self.E).sum(axis=0)).ravel()
        self.root=np.sqrt(self.inverse_metric)
        weighted=self.B@diags(self.root)
        norm=np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
        # A tiny cut fragment can have identically zero face interpolation.
        # Its mass equation is exactly 0=0, not an independent pressure DOF.
        # Remove ONLY exact null equations, retain/check their original mass
        # balance, and report the unresolved volume. Never discard a small
        # nonzero row, nonzero RHS, or a nontrivial fluid volume.
        null=norm==0
        if null[-1] or np.any(self.target[null]!=0):raise ValueError('Inconsistent null mass constraint')
        null_cells=np.flatnonzero(active)[null[:-1]]
        null_volume=float(g.volume.ravel(order='F')[null_cells].sum()/g.volume.sum())
        if null_volume>1e-6:raise ValueError('Unresolved zero-flux fluid volume exceeds 1e-6 of passage')
        self.pressure_active=active.copy();self.pressure_active[null_cells]=False
        self.pressure_defined=self.pressure_active.reshape(g.shape,order='F')
        if np.any(null):
            self.B=self.B[~null];self.target=self.target[~null];weighted=weighted[~null];norm=norm[~null]
        self.scale=1/norm;self.A=diags(self.scale)@weighted
        # Cache the fixed-geometry pressure matrix; retain every nonzero row.
        started=time.monotonic();self.factor=None
        if pressure_solver=='amg_cg':
            from .pressure_linear import AMGPressure
            self.iterative=AMGPressure(self.A,self.scale)
        else:
            normal=(self.A@self.A.T).tocsc()
            try:self.factor=splu(normal)
            except RuntimeError:self.factor=None
        self.audit=dict(free_velocity_dofs=nfree,ghost_constraints=len(ghost_rows),max_ghost_ratio=max(ratios),
            neighbour_order='Integer lattice squared distance, then global index; complete KD distance shell before truncation',
            ghost_topology_sha256=hashlib.sha256(np.concatenate([self.free,self.ghost_rows,self.ghost_targets]).astype('<i8').tobytes()).hexdigest(),
            active_pressure_cells=int(self.pressure_active.sum()),null_mass_rows=int(null.sum()),null_flux_volume_fraction=null_volume,
            null_constraint_scope='Exact 0=0 rows only; all occupied-cell mass defects still checked; pressure undefined in null cells',
            factor_nnz=int(self.factor.nnz) if self.factor else 0,factor_seconds=time.monotonic()-started,
            factor_nnz_scope='SuperLU internal nnz; explicit L/U CSC copies are never materialized for diagnostics',
            actual_surface_interpolation=True,partial_face_centroid_flux=True,original_LICA_momentum_predictor=True,
            inlet_boundary='Prescribed total mass flow; velocity profile solved with native momentum, actual-surface wall constraints and mass projection',
            interpolation='Linear directional ghost interpolation at true represented-surface intercepts; not the original rotor-specific RHS_IBM routine')
        self.audit.update(self.iterative.audit if self.iterative else dict(pressure_solver='Sparse direct LU'))

    def pack(self,faces):return np.concatenate([q.ravel(order='F') for q in faces])
    def unpack(self,flat):return [flat[a:b].reshape(s,order='F').copy() for a,b,s in zip(self.offset[:-1],self.offset[1:],self.shapes)]

    def project(self,predictor,dt):
        u0=self.inverse_metric*(self.E.T@(self.pack(predictor)-self.constant))
        rhs=self.scale*(self.target-self.B@u0)
        if self.iterative is not None:
            lam=self.iterative.solve(rhs);correction=self.A.T@lam
        elif self.factor is None:
            trial=lsmr(self.A,rhs,atol=1e-13,btol=1e-13,maxiter=20000)
            correction=trial[0]
            dual=lsmr(self.A.T,correction,atol=1e-13,btol=1e-13,maxiter=20000)
            lam=dual[0]
        else:
            lam=self.factor.solve(rhs)
            for _ in range(4):
                residual=rhs-self.A@(self.A.T@lam)
                if np.max(abs(residual))<1e-13:break
                lam+=self.factor.solve(residual)
            correction=self.A.T@lam
        q=u0+self.root*correction;full=self.E@q+self.constant
        flux=self.F@full+self.flux_constant;div=self.D@flux
        # Residual relative to imposed throughflow, and full background cell
        # volume; no acceptance based only on a sparse-factor success flag.
        scale=self.inlet_speed*self.g.h**2
        mass_error=float(np.max(abs(div[self.active]))/scale)
        inlet=self.unpack(flux)[0][0].sum()*self.rho
        inlet_defect=float(abs(inlet-self.mass_flow)/self.mass_flow)
        ghost=float(np.max(abs(full[self.ghost_rows]+self.ghost_coefs*full[self.ghost_targets]),initial=0))
        if not np.isfinite(full).all() or mass_error>1e-8 or ghost>1e-10 or inlet_defect>1e-8:raise RuntimeError(f'IBM/mass projection failed: {mass_error}, {ghost}, {inlet_defect}')
        # Mobility is dt/(rho*full Cartesian dual volume). Exterior x faces
        # currently use the same volume; boundary pressure is therefore an
        # approximate first-order outlet convention, explicitly recorded.
        p=np.zeros(np.prod(self.g.shape));p[self.pressure_active]=self.rho*self.g.h**3/dt*(self.scale*lam)[:-1]
        drive=float(self.rho*self.g.h**3/dt*(self.scale*lam)[-1])
        return self.unpack(full),self.unpack(flux),p.reshape(self.g.shape,order='F'),dict(relative_local_mass_defect=mass_error,relative_prescribed_flow_defect=inlet_defect,max_wall_interpolation_residual_m_s=ghost,
            inlet_constraint_pressure_Pa=drive,outlet_reference_pressure_Pa=0.,constraint_pressure_work_W=drive*self.mass_flow/self.rho,
            pressure_scope='Projection multiplier in Pa with zero exterior outlet reference; requires adapter-specific pressure/energy verification')
