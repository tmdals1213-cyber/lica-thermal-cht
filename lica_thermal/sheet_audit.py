"""Cut-face connectivity check and true meshed porosity for the sheet comparison."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def check(g):
    if g.kind!='exchanger':raise ValueError('Requires a two-stream exchanger')
    result={};h=g.h
    if np.any((g.node_field[0]>0)&(g.node_field[1]>0)):raise ValueError('Overlapping streams')
    result['core_solid_fraction']=float(g.volume[0][np.ix_(*[(v>lo)&(v<hi) for v,lo,hi in zip(g.centres,[.016,.002,.002],[.064,.026,.026])])].mean()/h**3)
    for j,name in [(1,'hot'),(2,'cold')]:
        vol=g.volume[j];active=vol>0
        ids=np.full(vol.shape,-1,dtype=np.int32);ids[active]=np.arange(active.sum())
        u=[];v=[]
        for axis in range(3):
            a=np.moveaxis(g.faces[axis][j],axis,0);k=np.moveaxis(ids,axis,0)
            if axis and (a[0].sum()+a[-1].sum()>1e-17):raise ValueError('Lateral leakage')
            ij=a[1:-1]>0;x=k[:-1][ij];y=k[1:][ij]
            ok=(x>=0)&(y>=0)
            if a[1:-1][ij][~ok].sum()>1e-11*h*h:raise ValueError('Unattached aperture')
            u.append(x[ok]);v.append(y[ok])
        u,v=map(np.concatenate,(u,v));m=int(active.sum())
        conn=coo_matrix((np.ones(len(u),dtype=np.int8),(u,v)),shape=(m,m)).tocsr()
        n,l=connected_components(conn,directed=False)
        ports=g.faces[0][j][[0,-1]];port_cells=ids[[0,-1]][ports>0]
        if not len(port_cells) or port_cells.min()<0 or not np.all(ports.sum(axis=(1,2))>0):raise ValueError('Missing port')
        through=l[port_cells[0]]
        if not np.all(l[port_cells]==through):raise ValueError('Disconnected ports')
        outside=float(vol[active][l!=through].sum()/vol.sum())
        if outside>1e-12:raise ValueError('Isolated fluid pockets in '+name+' '+str(outside))
        result[name]=dict(connected_components=int(n),unconnected_fraction=outside,
            port_area_mm2=(ports.sum(axis=(1,2))*1e6).tolist(),volume_m3=float(vol.sum()))
    g.audit['connectivity']=result
    return result
