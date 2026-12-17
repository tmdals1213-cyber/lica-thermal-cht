"""Conforming piecewise-linear Gyroid cuts on a Cartesian background.

Six conforming tetrahedra per cell define one shared surface for volume,
aperture, centroid, interface heat exchange and velocity interpolation.
This is a geometric approximation to the analytic level set, not a voxel mask.
"""
from itertools import permutations, product
import numpy as np

PERIOD=.008
SHELL=PERIOD/12
WIDTH=.65
PERMS=list(permutations(range(3)))
CORNERS=np.array(list(product([0,1],repeat=3)))
TETS=[]
for perm in PERMS:
    p=np.zeros(3,dtype=int);v=[p.copy()]
    for axis in perm:p=p.copy();p[axis]=1;v.append(p)
    TETS.append([int(np.flatnonzero(np.all(CORNERS==q,axis=1))[0]) for q in v])


def measures(points):
    if points.shape[1]==4:
        volume=abs(np.linalg.det(points[:,1:]-points[:,:1]))/6
    else:volume=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)/2
    return volume,volume[:,None]*points.mean(axis=1)


def positive_simplex(points, values, surface=False):
    """Exact positive halfspace volume/area and first moment of linear simplex."""
    count=points.shape[1];positive=values>0;number=positive.sum(axis=1)
    full,moment=measures(points);amount=np.where(number==count,full,0.)
    first=np.where((number==count)[:,None],moment,0.)
    patches=[]
    for ninside in range(1,count):
        selected=np.flatnonzero(number==ninside)
        if not len(selected):continue
        order=np.argsort(~positive[selected],axis=1,kind='stable')
        p=np.take_along_axis(points[selected],order[:,:,None],axis=1)
        f=np.take_along_axis(values[selected],order,axis=1)
        def intersection(a,b):
            t=f[:,a]/(f[:,a]-f[:,b]);return p[:,a]+t[:,None]*(p[:,b]-p[:,a])
        if ninside==1:
            q=[intersection(0,j) for j in range(1,count)]
            a,m=measures(np.stack([p[:,0],*q],axis=1))
            triangles=[np.stack(q,axis=1)] if count==4 else []
        elif ninside==count-1:
            q=[intersection(count-1,j) for j in range(count-1)]
            outside,om=measures(np.stack([p[:,-1],*q],axis=1));a=full[selected]-outside;m=moment[selected]-om
            triangles=[np.stack(q,axis=1)] if count==4 else []
        else:
            ac,ad,bc,bd=intersection(0,2),intersection(0,3),intersection(1,2),intersection(1,3)
            parts=[np.stack(q,axis=1) for q in [(p[:,0],p[:,1],ac,ad),(p[:,1],ac,ad,bd),(p[:,1],ac,bc,bd)]]
            measures3=[measures(q) for q in parts];a=sum(q[0] for q in measures3);m=sum(q[1] for q in measures3)
            triangles=[np.stack([ac,bc,bd],axis=1),np.stack([ac,bd,ad],axis=1)]
        amount[selected]=a;first[selected]=m
        if surface:
            for triangle in triangles:
                ar,mo=measures(triangle);keep=ar>1e-30
                patches.append((selected[keep],ar[keep],mo[keep]/ar[keep,None],triangle[keep]))
    return amount,first,patches


def analytic(points,core_periods=2,harmonic=0.,width_mod=0.,axial_ratio=1.,transverse_ratio=1.,grade=0.):
    p=np.asarray(points);q=p.copy();q[...,0]=np.clip(q[...,0],.004,.004+core_periods*PERIOD)
    q=2*np.pi*(q-np.array([.004,SHELL,SHELL]))/PERIOD
    x,y,z=np.moveaxis(q,-1,0);x=x*axial_ratio
    fraction=np.clip((p[...,0]-.004)/(core_periods*PERIOD),0,1)
    envelope=np.where((fraction>0)&(fraction<1),np.sin(np.pi*fraction)**2,0.)
    if grade:
        # Integrate the axial wavenumber; do not use x / local_period(x).
        # The latter adds an unintended x*d(wavenumber)/dx distortion.
        integrated=fraction+grade*(fraction/2-np.sin(2*np.pi*fraction)/(4*np.pi))
        x=np.where(envelope>0,2*np.pi*core_periods*axial_ratio*integrated,x)
    if transverse_ratio!=1 or grade:
        ratio=transverse_ratio*(1+grade*envelope)
        yy=(y-np.pi)*ratio+np.pi;zz=(z-np.pi)*ratio+np.pi
        if transverse_ratio==1:
            y=np.where(envelope>0,yy,y);z=np.where(envelope>0,zz,z)
        else:y,z=yy,zz
    value=np.sin(x)*np.cos(y)+np.sin(y)*np.cos(z)+np.sin(z)*np.cos(x)
    if harmonic or width_mod:
        fraction=np.clip((p[...,0]-.004)/(core_periods*PERIOD),0,1)
        envelope=np.where((fraction>0)&(fraction<1),np.sin(np.pi*fraction)**2,0.)
        if harmonic:value=value+harmonic*envelope*(np.sin(2*x)*np.cos(2*y)+np.sin(2*y)*np.cos(2*z)+np.sin(2*z)*np.cos(2*x))
        if width_mod:value=value/(1+width_mod*envelope)
    return value


class GyroidCut:
    @classmethod
    def load(cls,path,audit):
        """Reuse exactly the represented geometry associated with saved flows."""
        g=cls.__new__(cls);g.audit=dict(audit);g.shape=tuple(audit['shape']);g.h=audit['spacing_m']
        g.n=round(PERIOD/g.h);g.core_periods=audit.get('core_periods',2)
        design=audit.get('design',{});g.harmonic=design.get('harmonic',0.);g.width_mod=design.get('width_mod',0.);g.axial_ratio=design.get('axial_ratio',1.)
        g.transverse_ratio=design.get('transverse_ratio',1.);g.grade=design.get('grade',0.)
        with np.load(path,allow_pickle=False) as data:
            g.volume=data['volume'].copy();g.phase_centroids=data['centroids'].copy();g.node_field=data['node_field'].copy()
            g.edges=[data['edge_'+str(d)].copy() for d in range(3)]
            g.faces=[data['area_'+str(d)].copy() for d in range(3)]
            g.face_centroids=[data['face_centroid_'+str(d)].copy() for d in range(3)]
            g.patches={k[6:]:data[k].copy() for k in data.files if k.startswith('patch_')}
        g.centres=[(e[:-1]+e[1:])/2 for e in g.edges];g.cell_volume=np.full(g.shape,g.h**3)
        g.cell_centres=np.stack(np.meshgrid(*g.centres,indexing='ij'),axis=-1)
        return g

    def __init__(self,n,core_periods=2,harmonic=0.,width_mod=0.,axial_ratio=1.,transverse_ratio=1.,grade=0.):
        if n<12 or n%12:raise ValueError('Use a multiple of 12 cells per period')
        if not isinstance(core_periods,int) or not 1<=core_periods<=8:raise ValueError('Use 1..8 complete axial core periods')
        if abs(harmonic)>.3 or abs(width_mod)>.4 or not 1<=axial_ratio<=2:raise ValueError('Geometry design bounds exceeded')
        if abs(core_periods*axial_ratio-round(core_periods*axial_ratio))>1e-10:raise ValueError('Axial cycles must be whole at fixed ports')
        if not 1<=transverse_ratio<=2 or not 0<=grade<=1 or max(transverse_ratio,axial_ratio)*(1+grade)>2:raise ValueError('Cell refinement design bounds exceeded')
        cycles=core_periods*axial_ratio*(1+grade/2)
        if abs(cycles-round(cycles))>1e-10:raise ValueError('Integrated graded axial cycles must be whole at ports')
        self.harmonic=float(harmonic);self.width_mod=float(width_mod);self.axial_ratio=float(axial_ratio)
        self.transverse_ratio=float(transverse_ratio);self.grade=float(grade)
        self.n=n;self.core_periods=core_periods;self.h=PERIOD/n;self.shape=((core_periods+1)*n,7*n//6,7*n//6)
        self.edges=[np.arange(m+1)*self.h for m in self.shape]
        self.centres=[(e[1:]+e[:-1])/2 for e in self.edges]
        self.cell_centres=np.stack(np.meshgrid(*self.centres,indexing='ij'),axis=-1)
        self.cell_volume=np.full(self.shape,self.h**3)
        self.node_field=analytic(np.stack(np.meshgrid(*self.edges,indexing='ij'),axis=-1),core_periods,harmonic,width_mod,axial_ratio,transverse_ratio,grade)

    def field(self,points,phase):
        """Same tetrahedral interpolant as the volume cuts, plus exact enclosure."""
        p=np.asarray(points);dims=p.shape[:-1];p=p.reshape(-1,3)
        scaled=p/self.h;idx=np.floor(scaled).astype(int)
        idx=np.minimum(np.maximum(idx,0),np.array(self.shape)-1);frac=scaled-idx
        order=np.argsort(-frac,axis=1,kind='stable');sorted_f=np.take_along_axis(frac,order,axis=1)
        weights=np.column_stack([1-sorted_f[:,0],sorted_f[:,0]-sorted_f[:,1],sorted_f[:,1]-sorted_f[:,2],sorted_f[:,2]])
        vertices=np.zeros((len(p),4,3),dtype=int)
        for j in range(3):
            vertices[:,j+1]=vertices[:,j];vertices[np.arange(len(p)),j+1,order[:,j]]=1
        vertices+=idx[:,None,:];values=self.node_field[tuple(np.moveaxis(vertices,-1,0))]
        f=(weights*values).sum(axis=1)*(1 if phase==1 else -1)-WIDTH
        # Scaling only makes this implicit function length-like; it is not SDF.
        result=np.minimum.reduce([f*PERIOD/(2*np.pi),p[:,1]-SHELL,PERIOD+SHELL-p[:,1],p[:,2]-SHELL,PERIOD+SHELL-p[:,2]])
        return result.reshape(dims)

    def build(self):
        h=self.h;nc=int(np.prod(self.shape));ids=np.arange(nc).reshape(self.shape)
        lower=self.cell_centres.reshape(-1,3)-h/2
        in_box=(lower[:,1]>=SHELL-1e-12)&(lower[:,1]+h<=SHELL+PERIOD+1e-12)&(lower[:,2]>=SHELL-1e-12)&(lower[:,2]+h<=SHELL+PERIOD+1e-12)
        selected=np.flatnonzero(in_box);base=lower[selected]
        p=base[:,None,:]+h*CORNERS[None,:,:];f=analytic(p,self.core_periods,self.harmonic,self.width_mod,self.axial_ratio,self.transverse_ratio,self.grade)
        volume=np.zeros((3,nc));mom=np.zeros((3,nc,3));patches=[];max_gradient=0.
        for tet in TETS:
            tp=p[:,tet];tf=f[:,tet]
            grad=np.linalg.solve(tp[:,1:]-tp[:,:1],(tf[:,1:]-tf[:,:1])[...,None])[...,0]
            max_gradient=max(max_gradient,float(np.linalg.norm(grad,axis=1).max()))
            for phase,sign in [(1,1),(2,-1)]:
                v,m,cut=positive_simplex(tp,sign*tf-WIDTH,True)
                volume[phase,selected]+=v;mom[phase,selected]+=m
                norm=np.linalg.norm(grad,axis=1)
                normal=np.divide(sign*grad,norm[:,None],out=np.zeros_like(grad),where=norm[:,None]>0)
                for index,area,point,tri in cut:
                    patches.append(dict(phase=np.full(len(index),phase),fluid=selected[index],solid=selected[index],
                                        area=area,point=point,normal=normal[index],triangles=tri))
        full=h**3;volume[0]=full-volume[1]-volume[2]
        mom[0]=self.cell_centres.reshape(-1,3)*full-mom[1]-mom[2]
        # Pure-cell tetrahedral summation can leave signed roundoff of a few ulps.
        # Snap only within 64 eps of analytically pure; report the amount.
        tol=64*np.finfo(float).eps*full;removed=float(np.sum(abs(volume[(volume<0)&(volume>=-tol)])))
        pure_volume_repairs=0
        for phase,sign in [(1,1),(2,-1)]:
            pure=selected[(volume[0,selected]<-tol)&np.all(sign*f-WIDTH>0,axis=1)]
            if len(pure):
                if np.any(abs(volume[3-phase,pure])>tol):raise ValueError('Pure cell has another fluid phase')
                pure_volume_repairs+=len(pure);volume[:,pure]=0;mom[:,pure]=0
                volume[phase,pure]=full;mom[phase,pure]=self.cell_centres.reshape(-1,3)[pure]*full
        if volume.min()<-tol:raise ValueError('Overlapping material volumes')
        tiny=abs(volume)<tol;volume[tiny]=0;mom[tiny]=0
        centroid=np.divide(mom,volume[:,:,None],out=np.broadcast_to(self.cell_centres.reshape(-1,3),(3,nc,3)).copy(),where=volume[:,:,None]>0)
        faces=[];face_centroids=[];face_shapes=[];pure_face_repairs=0
        for axis in range(3):
            shape=list(self.shape);shape[axis]+=1;face_shapes.append(tuple(shape))
            coords=self.centres.copy();coords[axis]=self.edges[axis]
            centre=np.stack(np.meshgrid(*coords,indexing='ij'),axis=-1).reshape(-1,3)
            tangents=[q for q in range(3) if q!=axis]
            offsets=np.zeros((4,3));offsets[:,tangents]=np.array([[0,0],[1,0],[1,1],[0,1]])-.5
            fp=centre[:,None,:]+h*offsets;ff=analytic(fp,self.core_periods,self.harmonic,self.width_mod,self.axial_ratio,self.transverse_ratio,self.grade)
            area=np.zeros((3,len(centre)));fm=np.zeros((3,len(centre),3))
            for tri in ([0,1,2],[0,2,3]):
                for phase,sign in [(1,1),(2,-1)]:
                    a,m,_=positive_simplex(fp[:,tri],sign*ff[:,tri]-WIDTH)
                    area[phase]+=a;fm[phase]+=m
            inside=(centre[:,1]>=SHELL-1e-12)&(centre[:,1]<=SHELL+PERIOD+1e-12)&(centre[:,2]>=SHELL-1e-12)&(centre[:,2]<=SHELL+PERIOD+1e-12)
            area[1:,~inside]=0;fm[1:,~inside]=0
            area[0]=h*h-area[1]-area[2];fm[0]=centre*h*h-fm[1]-fm[2]
            tol_a=64*np.finfo(float).eps*h*h
            # Subtracting distant physical coordinates can overestimate a pure
            # square by more than 64 eps at fine grids. For an analytically
            # uncut face ONLY, use its exact Cartesian area and first moment.
            # Keep cut-face overlap rejection and all tolerances unchanged.
            for phase,sign in [(1,1),(2,-1)]:
                pure=(area[0]<-tol_a)&inside&np.all(sign*ff-WIDTH>0,axis=1)
                if np.any(pure):
                    other=3-phase
                    if np.any(abs(area[other,pure])>tol_a):raise ValueError('Pure face has another fluid phase')
                    pure_face_repairs+=int(pure.sum())
                    area[:,pure]=0;fm[:,pure]=0
                    area[phase,pure]=h*h;fm[phase,pure]=centre[pure]*h*h
            if area.min()<-tol_a:raise ValueError('Overlapping face areas')
            a_tiny=abs(area)<tol_a;area[a_tiny]=0;fm[a_tiny]=0
            fc=np.divide(fm,area[:,:,None],out=np.broadcast_to(centre,(3,len(centre),3)).copy(),where=area[:,:,None]>0)
            # Exact planar fluid/housing contact on aligned inner enclosure faces.
            if axis in (1,2):
                for value,sgn in [(SHELL,1),(SHELL+PERIOD,-1)]:
                    surface=np.isclose(centre[:,axis],value,rtol=0,atol=h*1e-10)&inside
                    for phase in (1,2):
                        ix=np.flatnonzero(surface&(area[phase]>0));point=fc[phase,ix]
                        fluid_index=np.floor((point+np.eye(3)[axis]*sgn*h*1e-6)/h).astype(int)
                        solid_index=np.floor((point-np.eye(3)[axis]*sgn*h*1e-6)/h).astype(int)
                        normal=np.tile(np.eye(3)[axis]*sgn,(len(ix),1))
                        patches.append(dict(phase=np.full(len(ix),phase),fluid=np.ravel_multi_index(fluid_index.T,self.shape),
                            solid=np.ravel_multi_index(solid_index.T,self.shape),area=area[phase,ix].copy(),point=point,normal=normal,
                            triangles=np.full((len(ix),3,3),np.nan)))
                        area[phase,ix]=0 # impermeable housing; thermal exchange is paired above
            faces.append(area.reshape((3,*shape)));face_centroids.append(fc.reshape((3,*shape,3)))
        self.volume=volume.reshape((3,*self.shape));self.phase_centroids=centroid.reshape((3,*self.shape,3))
        self.faces=faces;self.face_centroids=face_centroids
        self.patches={key:np.concatenate([p[key] for p in patches]) for key in patches[0]}
        self.audit=dict(cells=nc,shape=list(self.shape),spacing_m=h,cut_cells=int(np.sum((volume>0).sum(axis=0)>1)),
            core_periods=self.core_periods,core_length_m=self.core_periods*PERIOD,domain_length_m=float(self.edges[0][-1]),
            design=dict(harmonic=self.harmonic,width_mod=self.width_mod,axial_ratio=self.axial_ratio,transverse_ratio=self.transverse_ratio,grade=self.grade),
            axial_core_cycles=self.core_periods*self.axial_ratio*(1+self.grade/2),
            minimum_nominal_period_m=PERIOD/(max(self.axial_ratio,self.transverse_ratio)*(1+self.grade)),
            nominal_cells_per_smallest_period=self.n/(max(self.axial_ratio,self.transverse_ratio)*(1+self.grade)),
            separator_distance_lower_bound_m=2*WIDTH/max_gradient,separator_lower_bound_cells=2*WIDTH/(max_gradient*h),
            phase_volume_m3=volume.sum(axis=1).tolist(),partition_error_m3=float(abs(volume.sum(axis=0)-full).max()),
            negative_roundoff_removed_m3=removed,interface_area_m2=[float(self.patches['area'][self.patches['phase']==p].sum()) for p in (1,2)],
            exact_pure_face_repairs=pure_face_repairs,exact_pure_volume_repairs=pure_volume_repairs,
            scope='Conforming piecewise-linear tetrahedral level-set cuts; exact measures of represented polyhedra, no centre-mask substitution')
        if self.audit['partition_error_m3']>1e-12*full:raise ValueError('Phase partition failed')
        return self

    def save(self,path):
        arrays=dict(volume=self.volume,centroids=self.phase_centroids,node_field=self.node_field)
        arrays.update({'edge_'+str(d):e for d,e in enumerate(self.edges)})
        for d in range(3):arrays['area_'+str(d)]=self.faces[d];arrays['face_centroid_'+str(d)]=self.face_centroids[d]
        arrays.update({'patch_'+k:v for k,v in self.patches.items()})
        np.savez_compressed(path,**arrays)
