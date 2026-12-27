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
from .pressure_direct import factorize


class ProjectionFailure(RuntimeError):
    """A candidate velocity failed the unchanged physical projection guards."""


class StreamGeometry:
    def __init__(self,g,phase):
        self.parent=g;self.phase=phase;self.reflect=phase==2
        self.shape=g.shape;self.edges=g.edges;self.centres=g.centres;self.h=g.h
        self.volume=g.volume[phase][::-1].copy() if self.reflect else g.volume[phase].copy()
        self.areas=[];self.face_centres=[]
        for d,(area,centroid) in enumerate(zip(g.faces,g.face_centroids)):
            a=area[phase].copy();c=centroid[phase].copy()
            if self.reflect:a=a[::-1].copy();c=c[::-1].copy();c[...,0]=g.edges[0][-1]-c[...,0]
            # An aperture centroid lies exactly on its Cartesian face plane.
            # Reflection/integration roundoff must not introduce interpolation
            # from a free interior velocity into a prescribed inlet face.
            dims=[1,1,1];dims[d]=len(g.edges[d])
            plane=np.broadcast_to(np.asarray(g.edges[d]).reshape(dims),a.shape)
            if np.max(abs(c[...,d]-plane)[a>0],initial=0)>g.h*1e-10:
                raise ValueError('Aperture centroid lies outside its face plane')
            c[...,d]=plane
            self.areas.append(a);self.face_centres.append(c)
    def field(self,p):
        q=np.asarray(p).copy()
        if self.reflect:q[...,0]=self.edges[0][-1]-q[...,0]
        return self.parent.field(q,self.phase)


class SurfaceProjection:
    def __init__(self,g,rho,mass_flow,pressure_solver='direct',inlet_profile=None,projection_metric='full',physical_refinement=False,local_mass_basis=False,direct_backend='superlu',direct_threads=None,developed_rectangular=False):
        if pressure_solver not in ('direct','amg_cg'):raise ValueError('Unsupported pressure solver')
        self.pressure_solver=pressure_solver;self.iterative=None
        self.physical_refinement=physical_refinement
        self.basis=None
        if local_mass_basis and (not physical_refinement or inlet_profile is None or projection_metric!='fluid_cut_test'):
            raise ValueError('Local mass basis requires prescribed inlet, physical refinement and fluid_cut_test')
        if physical_refinement and pressure_solver!='direct':raise ValueError('Physical refinement currently requires direct LU')
        if projection_metric not in ('full','fluid','fluid_cut_test'):raise ValueError('Unknown projection metric')
        if projection_metric=='fluid' and g.parent.audit.get('cold_plate_layout')!='rectangular_headers':
            raise ValueError('Fluid-only projection commissioning is restricted to the exact Cartesian plate')
        self.projection_metric=projection_metric
        self.g=g;self.rho=rho;self.shapes=[a.shape for a in g.areas]
        self.sizes=[a.size for a in g.areas];self.offset=np.r_[0,np.cumsum(self.sizes)]
        self.ndof=int(self.offset[-1]);points=[];free=[];inlet=[];coordinates=[];profiles=[]
        self.has_inlet_constraint=inlet_profile is None
        for d,shape in enumerate(self.shapes):
            c=g.centres.copy();c[d]=g.edges[d];coordinates.append(c)
            p=np.stack(np.meshgrid(*c,indexing='ij'),axis=-1).reshape(-1,3,order='F')
            fluid=g.field(p)>g.h*1e-10
            # A total mass-flow condition leaves the inlet profile to the
            # coupled momentum/pressure solution instead of prescribing a
            # centre-node profile incompatible with partial inlet apertures.
            prescribed=np.zeros(len(p),dtype=bool)
            profile=np.zeros(len(p))
            if inlet_profile is not None and d==0:
                prescribed=fluid&(abs(p[:,0]-g.edges[0][0])<g.h*1e-12)
                profile[prescribed]=inlet_profile(p[prescribed])
                if not np.isfinite(profile).all() or np.any(profile<0):raise ValueError('Invalid inlet profile')
            profiles.append(profile)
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
                constant[source[~is_free]]=-ratio[~is_free]*profiles[d][chosen[~is_free]]
                ratios.extend(ratio.tolist());ghost_rows.extend(source.tolist());ghost_targets.extend(target.tolist());ghost_coefs.extend(ratio.tolist());surface_points.extend(hit.tolist())
            fixed=np.flatnonzero(inlet[d]);constant[fixed+off]=profiles[d][fixed]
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
        if type(developed_rectangular) is not bool:
            raise ValueError('Expected a boolean rectangular axial switch')
        if developed_rectangular:
            if (pressure_solver!='direct' or inlet_profile is not None or projection_metric!='full'
                    or local_mass_basis or physical_refinement):
                raise ValueError('Developed duct requires the direct total-flow pressure map')
            from .water_aperture import rectangular_interpolation
            self.G=rectangular_interpolation(g,self.G,self.sizes[0],self.free)
        aperture=np.concatenate([a.ravel(order='F') for a in g.areas]);self.F=diags(aperture)@self.G
        inlet_area=float(g.areas[0][0].sum())
        if inlet_area<=0:raise ValueError('Nonpositive inlet aperture integral')
        self.inlet_speed=mass_flow/(rho*inlet_area);self.constant=constant*self.inlet_speed
        inlet_rows=np.arange(self.sizes[0]).reshape(self.shapes[0],order='F')[0].ravel()
        if inlet_profile is not None:
            imposed=float((self.F@self.constant)[inlet_rows].sum())
            if imposed<=0:raise ValueError('Inlet profile has no positive aperture-integrated flux')
            self.constant*=mass_flow/(rho*imposed)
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
        if inlet_profile is None:
            self.B=vstack([mass,inlet_operator],format='csr')
            self.target=np.r_[-(self.D@(self.F@self.constant+self.flux_constant))[active],mass_flow/rho]
        else:
            inlet_operator.eliminate_zeros()
            if inlet_operator.nnz:raise ValueError('Prescribed inlet aperture still depends on free velocity')
            self.B=mass;self.target=-(self.D@(self.F@self.constant+self.flux_constant))[active]
        self.B.eliminate_zeros()
        self.mass_flow=mass_flow
        # Eliminate the ghost equations in the FULL native face kinetic metric.
        # Ignoring ghost entries and projecting only free predictor values is
        # not the joint constrained momentum problem and can amplify energy.
        # Each current E row has one coefficient, so E^T E is exactly diagonal.
        self.inverse_metric=1/np.asarray(self.E.multiply(self.E).sum(axis=0)).ravel()
        if projection_metric in ('fluid','fluid_cut_test'):self.inverse_metric=np.ones(nfree)
        self.root=np.sqrt(self.inverse_metric)
        weighted=self.B@diags(self.root)
        norm=np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
        # A tiny cut fragment can have identically zero face interpolation.
        # Its mass equation is exactly 0=0, not an independent pressure DOF.
        # Remove ONLY exact null equations, retain/check their original mass
        # balance, and report the unresolved volume. Never discard a small
        # nonzero row, nonzero RHS, or a nontrivial fluid volume.
        null=norm==0
        if (self.has_inlet_constraint and null[-1]) or np.any(self.target[null]!=0):raise ValueError('Inconsistent null mass constraint')
        null_cells=np.flatnonzero(active)[null[:-1] if self.has_inlet_constraint else null]
        null_volume=float(g.volume.ravel(order='F')[null_cells].sum()/g.volume.sum())
        if null_volume>1e-6:raise ValueError('Unresolved zero-flux fluid volume exceeds 1e-6 of passage')
        self.pressure_active=active.copy();self.pressure_active[null_cells]=False
        self.pressure_defined=self.pressure_active.reshape(g.shape,order='F')
        if np.any(null):
            self.B=self.B[~null];self.target=self.target[~null];weighted=weighted[~null];norm=norm[~null]
        self.plane_expansion=None
        if developed_rectangular:
            # Transverse momentum gives uniform pressure on each x plane
            # for the fully developed axial subspace. Sum the mass equations
            # in that basis, then check the original flux in EVERY cell.
            if np.any(null):
                raise ValueError('Unresolved pressure cells in developed duct')
            nx=g.shape[0]
            planes=np.r_[np.flatnonzero(active)%nx,nx]
            self.plane_expansion=coo_matrix((np.ones(len(planes)),(np.arange(len(planes)),planes)),
                                            shape=(len(planes),nx+1)).tocsr()
            self.B=(self.plane_expansion.T @ self.B).tocsr()
            self.target=self.plane_expansion.T @ self.target
            weighted=self.B@diags(self.root)
            norm=np.sqrt(np.asarray(weighted.multiply(weighted).sum(axis=1)).ravel())
            if np.any(norm<=0):raise ValueError('Degenerate duct pressure basis')
        self.scale=1/norm;self.A=diags(self.scale)@weighted
        if local_mass_basis:
            from .pressure_basis import LocalMassBasis
            xyz=np.array(np.unravel_index(np.flatnonzero(self.pressure_active),g.shape,order='F')).T
            self.basis=LocalMassBasis(self.A.tocsr(),xyz,self.scale*self.target)
            self.A=self.basis.A
            defined=self.pressure_active.copy()
            defined[np.flatnonzero(defined)[self.basis.ambiguous]]=False
            self.pressure_defined=defined.reshape(g.shape,order='F')
        # Cache the fixed-geometry pressure matrix; retain every nonzero row.
        started=time.monotonic();self.factor=None
        if pressure_solver=='amg_cg':
            from .pressure_linear import AMGPressure
            self.iterative=AMGPressure(self.A,self.scale)
        else:
            normal=(self.A@self.A.T).tocsc()
            try:
                if self.basis is None:self.factor=factorize(normal,direct_backend,direct_threads)
                else:self.factor=factorize(normal,direct_backend,direct_threads,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=.01,options={'SymmetricMode':True})
            except RuntimeError:self.factor=None
        self.audit=dict(free_velocity_dofs=nfree,ghost_constraints=len(ghost_rows),max_ghost_ratio=max(ratios),
            neighbour_order='Integer lattice squared distance, then global index; complete KD distance shell before truncation',
            ghost_topology_sha256=hashlib.sha256(np.concatenate([self.free,self.ghost_rows,self.ghost_targets]).astype('<i8').tobytes()).hexdigest(),
            active_pressure_cells=int(self.pressure_active.sum()),null_mass_rows=int(null.sum()),null_flux_volume_fraction=null_volume,
            null_constraint_scope='Exact 0=0 rows only; all occupied-cell mass defects still checked; pressure undefined in null cells',
            factor_nnz=int(self.factor.nnz) if self.factor else 0,factor_seconds=time.monotonic()-started,
            factor_nnz_scope='Direct-solver internal factor nnz; explicit L/U CSC copies are not materialized',
            actual_surface_interpolation=True,partial_face_centroid_flux=True,original_LICA_momentum_predictor=True,
            inlet_boundary='Prescribed total mass flow; velocity profile solved with native momentum, actual-surface wall constraints and mass projection',
            interpolation='Linear directional ghost interpolation at true represented-surface intercepts; not the original rotor-specific RHS_IBM routine')
        self.audit.update(self.iterative.audit if self.iterative else dict(pressure_solver='Sparse direct LU',direct_backend=direct_backend,direct_threads=direct_threads))
        self.audit['projection_metric']=projection_metric
        self.audit['physical_constraint_refinement']=physical_refinement
        if developed_rectangular:
            self.audit.update(partial_face_centroid_flux=False,pressure_planes=g.shape[0],
                              pressure_basis='One pressure per axial plane for developed flow',
                              original_LICA_momentum_predictor=False,
                              inlet_boundary='Prescribed mass rate in a fully developed rectangular passage',
                              axial_flux='Integrated bilinear hats with no-slip endpoints',
                              transverse_flux='Original aperture centroid interpolation')
        if self.basis is not None:self.audit['local_mass_basis']=self.basis.audit
        if inlet_profile is not None:self.audit['inlet_boundary']='Prescribed nonnegative velocity profile, normalized by actual aperture-integrated flux; open outlet'

    def set_mass_flow(self,mass_flow):
        if mass_flow<=0:raise ValueError('Positive flow required')
        ratio=mass_flow/self.mass_flow
        self.mass_flow=mass_flow;self.inlet_speed*=ratio;self.constant*=ratio;self.target*=ratio

    def pack(self,faces):return np.concatenate([q.ravel(order='F') for q in faces])
    def unpack(self,flat):return [flat[a:b].reshape(s,order='F').copy() for a,b,s in zip(self.offset[:-1],self.offset[1:],self.shapes)]

    def project(self,predictor,dt):
        if self.plane_expansion is not None and (not np.isfinite(dt) or dt<=0):
            raise ValueError('Positive projection increment required')
        u0=self.inverse_metric*(self.E.T@(self.pack(predictor)-self.constant))
        if self.projection_metric in ('fluid','fluid_cut_test'):u0=self.pack(predictor)[self.free]
        if self.basis is not None:
            if self.factor is None:raise ProjectionFailure('Local mass basis requires successful sparse LU')
            reduced_target=self.basis.target(self.scale*self.target)
            rhs=reduced_target-self.A@u0
        else:rhs=self.scale*(self.target-self.B@u0)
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
        refinements=0
        if self.physical_refinement:
            # Refine the actual velocity constraints, including cancellation
            # in u0 + correction. Do not relax or remove physical equations.
            for _ in range(8):
                mass_defect=float(np.max(abs(div))/scale)
                port=float(self.unpack(flux)[0][0].sum()*self.rho)
                if max(mass_defect,abs(port/self.mass_flow-1))<=1e-11:break
                defect=(reduced_target-self.A@q) if self.basis is not None else self.scale*(self.target-self.B@q)
                dl=self.factor.solve(defect)
                q+=self.root*(self.A.T@dl);lam+=dl;refinements+=1
                full=self.E@q+self.constant;flux=self.F@full+self.flux_constant;div=self.D@flux
        mass_error=float(np.max(abs(div[self.active]))/scale)
        if self.physical_refinement:mass_error=max(mass_error,float(np.max(abs(div))/scale))
        inlet=self.unpack(flux)[0][0].sum()*self.rho
        inlet_defect=float(abs(inlet-self.mass_flow)/self.mass_flow)
        ghost=float(np.max(abs(full[self.ghost_rows]+self.ghost_coefs*full[self.ghost_targets]),initial=0))
        if not np.isfinite(full).all() or mass_error>1e-8 or ghost>1e-10 or inlet_defect>1e-8:
            raise ProjectionFailure(f'IBM/mass projection failed: {mass_error}, {ghost}, {inlet_defect}; max predictor={np.max(abs(u0)):.8g} m/s; inlet={self.inlet_speed:.8g} m/s; refinements={refinements}')
        # Mobility is dt/(rho*full Cartesian dual volume). Exterior x faces
        # currently use the same volume; boundary pressure is therefore an
        # approximate first-order outlet convention, explicitly recorded.
        multiplier=self.scale*(self.basis.expand_dual(lam) if self.basis is not None else lam)
        if self.plane_expansion is not None:
            if np.max(abs(full[self.sizes[0]:]))>1e-10*self.inlet_speed:
                raise ProjectionFailure('Developed duct requires zero transverse velocity')
            multiplier=self.plane_expansion@multiplier
        p=np.zeros(np.prod(self.g.shape));p[self.pressure_active]=self.rho*self.g.h**3/dt*(multiplier[:-1] if self.has_inlet_constraint else multiplier)
        drive=float(self.rho*self.g.h**3/dt*multiplier[-1]) if self.has_inlet_constraint else None
        return self.unpack(full),self.unpack(flux),p.reshape(self.g.shape,order='F'),dict(relative_local_mass_defect=mass_error,relative_prescribed_flow_defect=inlet_defect,max_wall_interpolation_residual_m_s=ghost,
            physical_constraint_refinement_steps=refinements,relative_all_cell_mass_defect=float(np.max(abs(div))/scale),
            inlet_constraint_pressure_Pa=drive,outlet_reference_pressure_Pa=0.,constraint_pressure_work_W=drive*self.mass_flow/self.rho if drive is not None else None,
            pressure_scope='Projection multiplier in Pa with zero exterior outlet reference; requires adapter-specific pressure/energy verification')
