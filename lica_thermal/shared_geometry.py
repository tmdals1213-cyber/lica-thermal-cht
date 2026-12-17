"""Body-map export shared by native momentum/SST and thermal assembly."""
from pathlib import Path
import numpy as np


def wall_distances(model,periodic=(0,0,1),wall_sides=(2,3)):
    shape=model.shape;edges=model.edges;indices=np.indices(shape).reshape(3,-1,order='F').T
    centres=np.column_stack([(.5*(e[1:]+e[:-1]))[indices[:,a]] for a,e in enumerate(edges)])
    lower=[];upper=[]
    for axis,face in enumerate(model.internal):
        i,j=face['i'],face['j'];mixed=model.fluid[i]!=model.fluid[j]
        left=indices[i[mixed]];right=indices[j[mixed]]
        lo=np.column_stack([edges[a][left[:,a]] for a in range(3)])
        hi=np.column_stack([edges[a][left[:,a]+1] for a in range(3)])
        lo[:,axis]=hi[:,axis]=edges[axis][right[:,axis]]
        lower.append(lo);upper.append(hi)
    for face in model.boundaries:
        axis,side=face['axis'],face['side']
        if 2*axis+side not in wall_sides:continue
        cell=face['cell'][model.fluid[face['cell']]];ind=indices[cell]
        lo=np.column_stack([edges[a][ind[:,a]] for a in range(3)])
        hi=np.column_stack([edges[a][ind[:,a]+1] for a in range(3)])
        lo[:,axis]=hi[:,axis]=edges[axis][0 if side==0 else -1];lower.append(lo);upper.append(hi)
    lo=np.concatenate(lower);hi=np.concatenate(upper)
    if not len(lo):raise ValueError('SST requires represented wall faces')
    for axis,flag in enumerate(periodic):
        if flag:
            shift=np.zeros(3);shift[axis]=edges[axis][-1]-edges[axis][0]
            lo=np.concatenate([lo-shift,lo,lo+shift]);hi=np.concatenate([hi-shift,hi,hi+shift])
    result=np.ones(model.n);fluid_ids=np.flatnonzero(model.fluid)
    for start in range(0,len(fluid_ids),256):
        ids=fluid_ids[start:start+256];point=centres[ids,None,:]
        delta=np.maximum(np.maximum(lo[None]-point,point-hi[None]),0.)
        result[ids]=np.sqrt(np.sum(delta*delta,axis=2).min(axis=1))
    if result.min()<=0 or not np.isfinite(result).all():raise ValueError('Invalid fluid wall distance')
    return result


def lattice_wall_distances(model,periodic=(0,0,1),wall_sides=(2,3)):
    """Exact rectangle distance at uniform-grid centres via a half-cell lattice.

    Each wall rectangle contains all possible tangential projections of a cell
    centre: its centre, edge midpoints and vertices. EDT on these points gives
    the same distance as the brute-force rectangle calculation, without its
    O(cells * wall faces) temporary arrays. This is still whole-cell geometry.
    """
    from scipy.ndimage import distance_transform_edt
    shape=np.asarray(model.shape);h=np.array([np.diff(e)[0] for e in model.edges])
    if any(not np.allclose(np.diff(e),v,rtol=1e-12,atol=1e-16) for e,v in zip(model.edges,h)):
        raise ValueError('Lattice wall distance requires a uniform grid per axis')
    flags=np.asarray(periodic,dtype=int);offset=2*shape*flags
    lattice=np.ones(tuple(2*shape*(1+2*flags)+1),dtype=bool)
    indices=np.indices(model.shape).reshape(3,-1,order='F').T
    rectangles=[]
    for axis,face in enumerate(model.internal):
        i,j=face['i'],face['j'];mixed=model.fluid[i]!=model.fluid[j]
        p=2*indices[i[mixed]];p[:,axis]+=2
        rectangles.append((axis,p))
    for face in model.boundaries:
        axis,side=face['axis'],face['side']
        if 2*axis+side not in wall_sides:continue
        p=2*indices[face['cell'][model.fluid[face['cell']]]]
        if side:p[:,axis]+=2
        rectangles.append((axis,p))
    import itertools
    shifts=list(itertools.product(*[(-2*n,0,2*n) if f else (0,) for n,f in zip(shape,flags)]))
    for axis,p in rectangles:
        tangent=[a for a in range(3) if a!=axis]
        for a,b in itertools.product(range(3),repeat=2):
            points=p.copy();points[:,tangent[0]]+=a;points[:,tangent[1]]+=b
            for shift in shifts:
                q=points+offset+np.asarray(shift)
                lattice[tuple(q.T)]=False
    if lattice.all():raise ValueError('SST requires represented wall faces')
    distance=distance_transform_edt(lattice,sampling=h/2)
    centres=2*indices+1+offset
    out=distance[tuple(centres.T)];out[~model.fluid]=1.
    if out.min()<=0 or not np.isfinite(out).all():raise ValueError('Invalid lattice wall distance')
    return out


def export_native(model,path,method='brute_force'):
    if method not in ('brute_force','uniform_lattice'):raise ValueError('Unknown wall distance method')
    distance=lattice_wall_distances(model) if method=='uniform_lattice' else wall_distances(model)
    with Path(path).open('w',encoding='utf-8') as stream:
        stream.write(' '.join(map(str,model.shape))+'\n')
        np.savetxt(stream,np.column_stack([model.fluid.astype(int),distance]),fmt=['%d','%.17g'])
    return distance
