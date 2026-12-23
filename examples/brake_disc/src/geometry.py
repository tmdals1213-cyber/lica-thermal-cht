"""Extruded 128-sided annular disc: no tetrahedral edge bevel.
Cell/face measures and thermal interfaces share the same polygonal surface.
"""
from common import *
N=128
angles=(np.arange(N)+.5)*2*np.pi/N
NORMALS=np.column_stack([np.cos(angles),np.sin(angles)])
def clip(poly,axis,value,sign):
    if len(poly)==0:return poly
    out=[];last=poly[-1];fl=sign*(last[axis]-value)
    for point in poly:
        fp=sign*(point[axis]-value)
        if (fp>=0)!=(fl>=0):out.append(last+(point-last)*fl/(fl-fp))
        if fp>=0:out.append(point)
        last=point;fl=fp
    return np.asarray(out).reshape(-1,2)
def area_moment(poly):
    if len(poly)<3:return 0.,np.zeros(2)
    origin=poly[0].copy();poly=poly-origin;q=np.roll(poly,-1,axis=0);a=poly[:,0]*q[:,1]-q[:,0]*poly[:,1]
    area=.5*a.sum();return area,((poly+q)*a[:,None]).sum(0)/6+area*origin
class BrakeCut:
    def __init__(self,cfg):
        self.cfg=cfg;self.h=float(cfg['spacing_m']);self.shape=tuple(cfg['shape'])
        self.edges=[np.arange(n+1)*self.h for n in self.shape];self.centres=[(e[:-1]+e[1:])/2 for e in self.edges]
        self.cell_centres=np.stack(np.meshgrid(*self.centres,indexing='ij'),axis=-1);self.cell_volume=np.full(self.shape,self.h**3)
        self.center=np.array(cfg['disc']['center_m']);self.R=cfg['disc']['outer_radius_m'];self.ri=cfg['disc']['inner_radius_m'];self.thick=cfg['disc']['thickness_m']
        self.axlo=self.center[0]-self.thick/2;self.axhi=self.center[0]+self.thick/2
        aa=np.arange(N)*2*np.pi/N;self.polys=[self.center[1:]+r*np.column_stack([np.cos(aa),np.sin(aa)]) for r in (self.R,self.ri)]
    def analytic(self,p):return self.field(p)
    def field(self,points,phase=1):
        p=np.asarray(points);s=p.shape[:-1];q=p.reshape(-1,3);r=q[:,1:]-self.center[1:];radial=np.full(len(q),-np.inf)
        for n in NORMALS:radial=np.maximum(radial,r@n)
        a=np.maximum.reduce([abs(q[:,0]-self.center[0])-self.thick/2,radial-self.R*np.cos(np.pi/N),self.ri*np.cos(np.pi/N)-radial])
        if phase==1:a=np.minimum.reduce([a,q[:,1],self.edges[1][-1]-q[:,1],q[:,2],self.edges[2][-1]-q[:,2]])
        elif phase==0:a=-a
        else:raise ValueError('Only air and iron are present')
        return a.reshape(s)
    def normals(self,p):
        e=self.h*1e-6;v=np.stack([(self.field(p+np.eye(3)[d]*e)-self.field(p-np.eye(3)[d]*e))/(2*e) for d in range(3)],axis=-1)
        return v/np.linalg.norm(v,axis=1)[:,None]
    def radial_measure(self,y,z):
        result=[]
        for base in self.polys:
            poly=base
            for ax,lo in [(0,y),(1,z)]:poly=clip(clip(poly,ax,lo,1),ax,lo+self.h,-1)
            result.append(area_moment(poly))
        return result[0][0]-result[1][0],result[0][1]-result[1][1]
    def line_measure(self,fixed_axis,fixed,lo):
        out=[];variable=1-fixed_axis
        for r in (self.R,self.ri):
            low=lo;high=lo+self.h;apo=r*np.cos(np.pi/N)
            for n in NORMALS:
                c=apo-n[fixed_axis]*(fixed-self.center[fixed_axis+1])+n[variable]*self.center[variable+1]
                if abs(n[variable])<1e-14:
                    if c<0:low=1.;high=0.;break
                elif n[variable]>0:high=min(high,c/n[variable])
                else:low=max(low,c/n[variable])
            length=max(0.,high-low);out.append((length,length*(low+high)/2))
        return out[0][0]-out[1][0],out[0][1]-out[1][1]
    def build(self):
        h=self.h;shape=self.shape;nc=int(np.prod(shape));v=np.zeros((3,*shape));m=np.zeros((3,*shape,3));center=self.cell_centres;rad=np.zeros(shape[1:]);rm=np.zeros((*shape[1:],2));patch=[]
        for j,y in enumerate(self.edges[1][:-1]):
            for k,z in enumerate(self.edges[2][:-1]):
                if np.linalg.norm(np.array([y+h/2,z+h/2])-self.center[1:])>self.R+h:continue
                rad[j,k],rm[j,k]=self.radial_measure(y,z)
        axlen=np.maximum(0,np.minimum(self.edges[0][1:],self.axhi)-np.maximum(self.edges[0][:-1],self.axlo));axc=(np.minimum(self.edges[0][1:],self.axhi)+np.maximum(self.edges[0][:-1],self.axlo))/2
        v[0]=axlen[:,None,None]*rad;m[0,...,0]=v[0]*axc[:,None,None];m[0,...,1:]=axlen[:,None,None,None]*rm
        full=h**3;v[1]=full-v[0];m[1]=center*full-m[0]
        def add(i,j,k,area,point,normal):
            if area>1e-18:patch.append((np.ravel_multi_index((i,j,k),shape),area,point,normal))
        for x,nx in [(self.axlo,-1),(self.axhi,1)]:
            i=int(np.floor(x/h))
            for j,k in zip(*np.where(rad>1e-18)):
                yz=rm[j,k]/rad[j,k];add(i,j,k,rad[j,k],[x,*yz],[nx,0,0])
        for inner,poly in enumerate(self.polys):
            for a,b,n in zip(poly,np.roll(poly,-1,axis=0),NORMALS):
                low=np.maximum(0,np.floor(np.minimum(a,b)/h).astype(int));high=np.minimum(np.array(shape[1:])-1,np.floor(np.maximum(a,b)/h).astype(int))
                for j in range(low[0],high[0]+1):
                    for k in range(low[1],high[1]+1):
                        t0=0.;t1=1.;delta=b-a
                        for d,index in enumerate((j,k)):
                            if abs(delta[d])<1e-16:
                                if not index*h-1e-14<=a[d]<=(index+1)*h+1e-14:t1=-1
                            else:
                                ts=sorted([(index*h-a[d])/delta[d],((index+1)*h-a[d])/delta[d]]);t0=max(t0,ts[0]);t1=min(t1,ts[1])
                        if t1<=t0:continue
                        length=(t1-t0)*np.linalg.norm(delta);yz=a+(t0+t1)/2*delta
                        for i in np.flatnonzero(axlen>0):add(i,j,k,length*axlen[i],[axc[i],*yz],[0,*((1 if inner==0 else -1)*n)])
        tol=128*np.finfo(float).eps*full;v[abs(v)<tol]=0.;m[v==0]=0
        if np.min(v)<0:raise ValueError('Negative geometric volume '+str((v.min(), rad.min(), rad.max(), h*h)))
        self.volume=v;self.phase_centroids=np.divide(m,v[...,None],out=np.broadcast_to(center,(3,*shape,3)).copy(),where=v[...,None]>0)
        self.faces=[];self.face_centroids=[]
        for axis in range(3):
            fs=list(shape);fs[axis]+=1;coords=self.centres.copy();coords[axis]=self.edges[axis];c=np.stack(np.meshgrid(*coords,indexing='ij'),axis=-1);ar=np.zeros((3,*fs));fm=np.zeros((3,*fs,3))
            if axis==0:
                inside=(self.edges[0]>self.axlo)&(self.edges[0]<self.axhi);ar[0]=inside[:,None,None]*rad;fm[0,...,0]=ar[0]*self.edges[0][:,None,None];fm[0,...,1:]=inside[:,None,None,None]*rm
            else:
                radial_shape=fs[1:];line=np.zeros(radial_shape);mom=np.zeros(radial_shape)
                for j in range(radial_shape[0]):
                    for k in range(radial_shape[1]):
                        fixed=self.edges[axis][j if axis==1 else k];lo=self.edges[3-axis][k if axis==1 else j]
                        if abs(fixed-self.center[axis])>self.R:continue
                        line[j,k],mom[j,k]=self.line_measure(axis-1,fixed,lo)
                ar[0]=axlen[:,None,None]*line;fm[0,...,0]=ar[0]*axc[:,None,None];fm[0,...,axis]=ar[0]*c[...,axis];fm[0,...,3-axis]=axlen[:,None,None]*mom
            ar[1]=h*h-ar[0];fm[1]=c*h*h-fm[0];ar[abs(ar)<128*np.finfo(float).eps*h*h]=0.;fm[ar==0]=0.
            if ar.min()<0:raise ValueError('Negative geometric aperture')
            fc=np.divide(fm,ar[...,None],out=np.broadcast_to(c,(3,*fs,3)).copy(),where=ar[...,None]>0);self.faces.append(ar);self.face_centroids.append(fc)
        indices,area,point,normal=zip(*patch);indices=np.array(indices);self.patches=dict(phase=np.ones(len(patch),int),fluid=indices,solid=indices,area=np.array(area),point=np.array(point),normal=np.array(normal))
        if np.any(v[0].ravel()[indices]<=0)|np.any(v[1].ravel()[indices]<=0):raise ValueError('Patch lacks occupied thermal support')
        exact=np.pi*(self.R**2-self.ri**2)*self.thick
        self.node_field=self.field(np.stack(np.meshgrid(*self.edges,indexing='ij'),axis=-1))
        self.audit=dict(shape=list(shape),cells=nc,spacing_m=h,cut_cells=int(np.sum((v[0]>0)&(v[1]>0))),represented_solid_volume_m3=float(v[0].sum()),analytic_solid_volume_m3=exact,relative_geometry_volume_difference=float(v[0].sum()/exact-1),partition_error_m3=float(np.max(abs(v[:2].sum(0)-full))),interface_area_m2=float(np.sum(area)),geometry='128-sided extruded annulus; common exact polygonal volumes, apertures, thermal interfaces and ghost surface',scope='Insulated test duct; hub/wheel/caliper appear only in context graphics')
        return self
    def save(self,path):
        arrays=dict(volume=self.volume,centroids=self.phase_centroids,node_field=self.node_field)
        for d in range(3):arrays['edge_'+str(d)]=self.edges[d];arrays['area_'+str(d)]=self.faces[d];arrays['face_centroid_'+str(d)]=self.face_centroids[d]
        arrays.update({'patch_'+k:v for k,v in self.patches.items()});np.savez_compressed(path,**arrays)
