"""Shared tetrahedral cut geometry for isolated CPU-loop CFD components.

Reuse the Gyroid simplex measures and surface IBM; no centre-mask geometry.
The rectangular outer solid envelope is adiabatic. HX port planes are at the
body ends; external protruding fittings belong to the later piping component.
"""
import numpy as np
from .gyroid_cut import CORNERS,TETS,positive_simplex,GyroidCut


class ComponentCut:
    def __init__(self,kind,h_mm=.5,pitch_mm=8.,cold_plate_layout='tapered_ports',family='gyroid',level=None,
                 axial_cycles=None,grade=0.,bend=0.,taper=0.):
        # Axial phase map. Both end planes and the transverse period stay fixed.
        if axial_cycles is not None and (int(axial_cycles)!=axial_cycles or not 4<=axial_cycles<=8):
            raise ValueError('Use an integral number of cycles across the 48 mm core')
        if not all(np.isfinite([grade,bend,taper])) or abs(grade)>.25 or abs(bend)>.60 or abs(taper)>.20:
            raise ValueError('Outside graded geometry parameter range')
        self.warp=(axial_cycles is not None or any((grade,bend,taper)))
        if self.warp and kind!='exchanger':raise ValueError('Sheet map requires exchanger')
        self.cycles=axial_cycles
        self.grade,self.bend,self.taper=grade,bend,taper
        if family not in ('gyroid','primitive','diamond'):raise ValueError('Unsupported sheet family')
        if level is not None and (not np.isfinite(level) or not 0<level<1):raise ValueError('Invalid dimensionless sheet level')
        if kind!='exchanger' and (level is not None or family!='gyroid'):raise ValueError('Sheet parameters only apply to exchangers')
        self.family=family;self.level=level
        if kind not in ('cold_plate','exchanger'): raise ValueError('Unknown component')
        if cold_plate_layout not in ('tapered_ports','rectangular_headers'):raise ValueError('Unknown cold-plate layout')
        self.kind=kind; self.h=float(h_mm)*1e-3; self.pitch=float(pitch_mm)*1e-3
        self.cold_plate_layout=cold_plate_layout
        lengths=np.array([40.,8.,40.] if kind=='cold_plate' else [80.,28.,28.])*1e-3
        self.shape=tuple(int(v) for v in np.rint(lengths/self.h))
        if not np.allclose(np.array(self.shape)*self.h,lengths,atol=1e-12): raise ValueError('Spacing must divide dimensions')
        self.edges=[np.arange(n+1)*self.h for n in self.shape]
        self.centres=[(e[:-1]+e[1:])/2 for e in self.edges]
        self.cell_centres=np.stack(np.meshgrid(*self.centres,indexing='ij'),axis=-1)
        self.node_field=self.analytic(np.stack(np.meshgrid(*self.edges,indexing='ij'),axis=-1))
        self.conditioned_nodes=0
        if self.warp and (grade or bend or taper):
            # Keep the sign (hence connectivity) of every sample. A near-zero
            # level can leave a triangle in a sub-roundoff tetrahedron. Keep
            # exact grid-aligned faces and port/header coordinates unchanged.
            cut=self.node_field[:,(self.edges[0]>.016000001)&(self.edges[0]<.063999999)]
            small=(np.abs(cut)>1.e-15)&(np.abs(cut)<self.h*1.e-3)
            self.conditioned_nodes=int(small.sum())
            cut[small]=np.copysign(self.h*1.e-3,cut[small])
            self.node_field[:,(self.edges[0]>.016000001)&(self.edges[0]<.063999999)]=cut

    def analytic(self,p):
        x,y,z=np.moveaxis(np.asarray(p)*1000,-1,0)
        if self.kind=='exchanger':
            x=x-40; y=y-14; z=z-14; k=2*np.pi/(self.pitch*1000)
            qx=(np.clip(x,-24,24)+24)*k; qy=(y+12)*k; qz=(z+12)*k
            if self.warp:
                # Positive axial derivative and unit-Jacobian lateral shear.
                u=np.clip((x+24)/48,0.,1.)
                cycles=self.cycles if self.cycles is not None else 48/(self.pitch*1000)
                qx=cycles*(2*np.pi*u+self.grade*np.sin(2*np.pi*u))
                qy=qy+self.bend*np.sin(np.pi*u)**2*np.sin(4*np.pi*u)
            if self.family=='gyroid':
                g=(np.sin(qx)*np.cos(qy)+np.sin(qy)*np.cos(qz)+np.sin(qz)*np.cos(qx))/k
            elif self.family=='primitive':
                g=(np.cos(qx)+np.cos(qy)+np.cos(qz))/k
            else:
                sx,sy,sz=np.sin(qx),np.sin(qy),np.sin(qz)
                cx,cy,cz=np.cos(qx),np.cos(qy),np.cos(qz)
                g=(sx*sy*sz+sx*cy*cz+cx*sy*cz+cx*cy*sz)/k
            t=np.clip((abs(x)-24)/12,0,1); w=1-3*t*t+2*t*t*t
            f=w*g+(1-w)*y
            # Dimensionless sheet level is not a physical wall thickness.
            # Blend only the core change back to the same header and port cut.
            half=.5 if self.level is None else .5+w*(self.level/k-.5)
            if self.warp and self.taper:
                half=half*(1+self.taper*np.sin(2*np.pi*u))
            cavity=np.minimum(38-abs(x),np.minimum(12-abs(y),12-abs(z)))
            out=[]
            for sign in (1,-1):
                bore=np.minimum(4-np.sqrt((y-sign*6)**2+z*z),abs(x)-35)
                out.append(np.maximum(np.minimum(cavity,sign*f-half),bore)*1e-3)
            return np.stack(out)
        if self.cold_plate_layout=='rectangular_headers':
            # Independent Cartesian commissioning geometry. Full-width inlet
            # and outlet represent ideal distributors; external fittings are
            # NOT included. All material planes align with h=1,.5,.25 mm.
            water=np.minimum.reduce([y-3,7-y,z-1,39-z])
            for zz in np.arange(4,37,4):
                fin=np.minimum.reduce([x-5,35-x,y-3,7-y,z-(zz-1),(zz+1)-z])
                water=np.minimum(water,-fin)
            return np.stack([water*1e-3,np.full_like(water,-1.)])
        # 4-mm-high water space over a 3-mm copper base, with plenums and
        # nine longitudinal fins. Exact dimensions are recorded in the audit.
        a=np.clip((np.minimum(x,40-x)-2)/6,0,1)
        half_width=4+15*(3*a*a-2*a*a*a)
        water=np.minimum(np.minimum(y-3,7-y),half_width-abs(z-20))
        for zz in np.linspace(4.8,35.2,9):
            fin=np.minimum.reduce([x-8,32-x,y-3,6.5-y,z-(zz-.5),(zz+.5)-z])
            water=np.minimum(water,-fin)
        return np.stack([water*1e-3,np.full_like(water,-1.)])

    def field(self,points,phase):
        if self.kind=='cold_plate' and self.cold_plate_layout=='rectangular_headers':
            return self.analytic(points)[phase-1]
        p=np.asarray(points); dims=p.shape[:-1]; p=p.reshape(-1,3)
        scaled=p/self.h; idx=np.clip(np.floor(scaled).astype(int),0,np.array(self.shape)-1); f=scaled-idx
        order=np.argsort(-f,axis=1,kind='stable'); sf=np.take_along_axis(f,order,axis=1)
        weights=np.column_stack([1-sf[:,0],sf[:,0]-sf[:,1],sf[:,1]-sf[:,2],sf[:,2]])
        v=np.zeros((len(p),4,3),dtype=int)
        for j in range(3):v[:,j+1]=v[:,j];v[np.arange(len(p)),j+1,order[:,j]]=1
        v+=idx[:,None,:]
        values=self.node_field[phase-1][tuple(np.moveaxis(v,-1,0))]
        return (weights*values).sum(axis=1).reshape(dims)

    def build(self):
        if self.kind=='cold_plate' and self.cold_plate_layout=='rectangular_headers':
            from .cartesian_plate import build
            return build(self)
        h=self.h; nc=int(np.prod(self.shape)); full=h**3
        lower=self.cell_centres.reshape(-1,3)-h/2
        volume=np.zeros((3,nc)); moment=np.zeros((3,nc,3)); patches=[]
        for start in range(0,nc,40000):
            ids=np.arange(start,min(start+40000,nc)); p=lower[ids,None,:]+h*CORNERS[None,:,:]
            node_index=np.array(np.unravel_index(ids,self.shape)).T[:,None,:]+CORNERS[None,:,:]
            f=self.node_field[(slice(None),*np.moveaxis(node_index,-1,0))]
            for tet in TETS:
                tp=p[:,tet]
                for phase in (1,2):
                    tf=f[phase-1][:,tet]
                    v,m,cuts=positive_simplex(tp,tf,True); volume[phase,ids]+=v; moment[phase,ids]+=m
                    if not cuts:continue
                    grad=np.linalg.solve(tp[:,1:]-tp[:,:1],(tf[:,1:]-tf[:,:1])[...,None])[...,0]
                    norm=np.linalg.norm(grad,axis=1); normal=grad/np.maximum(norm[:,None],1e-30)
                    for ix,area,point,tri in cuts:
                        # Also handles interfaces exactly on a Cartesian face:
                        # their solid and fluid are in DIFFERENT cells.
                        nn=normal[ix]; fi=np.floor((point+nn*h*1e-7)/h).astype(int); si=np.floor((point-nn*h*1e-7)/h).astype(int)
                        if np.any(fi<0)|np.any(si<0)|np.any(fi>=self.shape)|np.any(si>=self.shape):
                            raise ValueError('Material wall reaches an unsupported exterior thermal face')
                        patches.append(dict(phase=np.full(len(ix),phase),fluid=np.ravel_multi_index(fi.T,self.shape),solid=np.ravel_multi_index(si.T,self.shape),
                                            area=area,point=point,normal=nn,triangles=tri))
        volume[0]=full-volume[1]-volume[2]; moment[0]=self.cell_centres.reshape(-1,3)*full-moment[1]-moment[2]
        tol=256*np.finfo(float).eps*full
        if volume.min()<-tol:raise ValueError('Phase volume overlap')
        tiny=abs(volume)<tol; volume[tiny]=0; moment[tiny]=0
        cent=np.divide(moment,volume[:,:,None],out=np.broadcast_to(self.cell_centres.reshape(-1,3),(3,nc,3)).copy(),where=volume[:,:,None]>0)
        faces=[];face_centroids=[]
        for axis in range(3):
            shape=list(self.shape);shape[axis]+=1; coords=self.centres.copy(); coords[axis]=self.edges[axis]
            centre=np.stack(np.meshgrid(*coords,indexing='ij'),axis=-1).reshape(-1,3)
            offsets=np.zeros((4,3));offsets[:,[q for q in range(3) if q!=axis]]=np.array([[0,0],[1,0],[1,1],[0,1]])-.5
            area=np.zeros((3,len(centre))); fm=np.zeros((3,len(centre),3))
            for start in range(0,len(centre),40000):
                ix=np.arange(start,min(start+40000,len(centre)));fp=centre[ix,None,:]+h*offsets
                node_index=np.rint(fp/h).astype(int)
                ff=self.node_field[(slice(None),*np.moveaxis(node_index,-1,0))]
                for tri in ([0,1,2],[0,2,3]):
                    for phase in (1,2):
                        a,m,_=positive_simplex(fp[:,tri],ff[phase-1][:,tri]); area[phase,ix]+=a;fm[phase,ix]+=m
            area[0]=h*h-area[1]-area[2];fm[0]=centre*h*h-fm[1]-fm[2]
            tol_a=256*np.finfo(float).eps*h*h
            if area.min()<-tol_a:raise ValueError('Phase aperture overlap')
            tiny=abs(area)<tol_a;area[tiny]=0;fm[tiny]=0
            fc=np.divide(fm,area[:,:,None],out=np.broadcast_to(centre,(3,len(centre),3)).copy(),where=area[:,:,None]>0)
            faces.append(area.reshape((3,*shape)));face_centroids.append(fc.reshape((3,*shape,3)))
        self.volume=volume.reshape((3,*self.shape));self.phase_centroids=cent.reshape((3,*self.shape,3))
        self.faces=faces;self.face_centroids=face_centroids
        self.patches={key:np.concatenate([v[key] for v in patches]) for key in patches[0]}
        pp=self.patches
        if np.any(volume[pp['phase'],pp['fluid']]<=0)|np.any(volume[0,pp['solid']]<=0):raise ValueError('Patch references absent material')
        partition=float(abs(volume.sum(axis=0)-full).max())
        if partition>1e-12*full:raise ValueError('Material partition check failed')
        self.audit=dict(kind=self.kind,cells=nc,shape=list(self.shape),spacing_m=h,
                        design={'pitch_mm':self.pitch*1000},phase_volume_m3=volume.sum(axis=1).tolist(),partition_error_m3=partition,
                        interface_area_m2=[float(pp['area'][pp['phase']==j].sum()) for j in (1,2)],
                        outer_surface='Adiabatic rectangular solid envelope',
                        scope='Shared conforming tetrahedral phase cuts, actual aperture and interface measures; not voxel centre masks',
                        cold_plate_geometry_mm={'base_thickness':3,'water_height':4,'fin_height':3.5,'fin_width':1,'fins':9,'fin_length':24,'heater_footprint':[20,20]} if self.kind=='cold_plate' else None)
        if self.kind=='exchanger' and (self.level is not None or self.family!='gyroid'):
            self.audit['design'].update(family=self.family,dimensionless_level=self.level)
        if self.warp:
            self.audit['design'].update(axial_cycles=self.cycles,grade=self.grade,bend=self.bend,taper=self.taper,
                                        conditioned_nodes=self.conditioned_nodes,level_floor_m=self.h*1.e-3 if self.conditioned_nodes else 0.)
        if self.kind=='cold_plate':
            self.audit['cold_plate_layout']=self.cold_plate_layout
            if self.cold_plate_layout=='rectangular_headers':
                self.audit['cold_plate_geometry_mm']=dict(base_thickness=3,water_height=4,fin_height=4,fin_width=2,fins=9,fin_length=30,header_length=5,port_width=38,heater_footprint=[20,20])
                self.audit['port_scope']='Full-width rectangular ports / ideal external distributors. Different reference design from tapered-port plate; fitting pressure losses excluded.'
        return self

    save=GyroidCut.save
