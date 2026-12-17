"""Geometry/material preparation and a conservative Cartesian thermal operator.

Version 0.1 assigns whole cells to materials. Curved surfaces are stair-stepped;
this is NOT a sharp-interface/cut-cell thermal IBM or a mesh-independent claim.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.sparse import coo_matrix


def gyroid_field(geometry, xyz):
    """Nodal Gyroid approximation; its level width is NOT a physical thickness.

    The sheet occupies abs(F) <= level_half_width inside an explicit box.
    No signed-distance, exact minimal-surface or sharp-interface claim is made.
    """
    period = float(geometry['period_m'])
    width = float(geometry['level_half_width'])
    origin = np.asarray(geometry['origin_m'], dtype=float)
    lo, hi = np.asarray(geometry['lower_m'], dtype=float), np.asarray(geometry['upper_m'], dtype=float)
    if (not np.isfinite([period, width]).all() or period <= 0 or not 0 < width < 1.5
            or any(v.shape != (3,) or not np.isfinite(v).all() for v in (origin, lo, hi))
            or np.any(hi <= lo)):
        raise ValueError('Invalid bounded gyroid_sheet parameters')
    x, y, z = [2*np.pi*(a-b)/period for a, b in zip(xyz, origin)]
    return np.sin(x)*np.cos(y) + np.sin(y)*np.cos(z) + np.sin(z)*np.cos(x)


def inside(geometry, xyz, base):
    kind = geometry["type"]
    if kind == 'cell_mask':
        path=(base/geometry['file']).resolve()
        with np.load(path,allow_pickle=False) as data:
            mask=data['solid_mask']
            if mask.shape!=xyz[0].shape or mask.dtype!=np.bool_:
                raise ValueError('Cell mask must be boolean and match the complete grid')
            for axis,name in enumerate('xyz'):
                e=data['edges_'+name]
                if e.shape!=(mask.shape[axis]+1,) or not np.isfinite(e).all() or np.any(np.diff(e)<=0):
                    raise ValueError('Invalid cell-mask coordinate edges')
                shape=[1,1,1];shape[axis]=-1
                centres=((e[1:]+e[:-1])/2).reshape(shape)
                if not np.allclose(xyz[axis],centres,rtol=0,atol=1e-14):
                    raise ValueError('Cell-mask coordinates differ from the solver grid')
            return mask.copy()
    if kind == 'gyroid_sheet':
        field = gyroid_field(geometry, xyz)
        bounds = np.logical_and.reduce([(x >= a) & (x < b) for x, a, b in
                                        zip(xyz, geometry['lower_m'], geometry['upper_m'])])
        return bounds & (np.abs(field) <= geometry['level_half_width'])
    if kind == "box":
        lo, hi = np.asarray(geometry["lower_m"]), np.asarray(geometry["upper_m"])
        if np.any(hi <= lo): raise ValueError("Invalid box bounds")
        return np.logical_and.reduce([(x >= a) & (x < b) for x, a, b in zip(xyz, lo, hi)])
    if kind == "sphere":
        radius = float(geometry["radius_m"])
        if radius <= 0: raise ValueError("Nonpositive radius")
        return sum((x-c)**2 for x,c in zip(xyz, geometry["centre_m"])) < radius**2
    if kind in ("cylinder", "cylinder_exterior"):
        axis = int(geometry["axis"])
        radius = float(geometry["radius_m"])
        if axis not in (0,1,2) or radius <= 0: raise ValueError("Invalid cylinder")
        radial = sum((xyz[a]-geometry["centre_m"][a])**2 for a in range(3) if a != axis)
        radial_mask = radial < radius**2 if kind == "cylinder" else radial >= radius**2
        return radial_mask & (xyz[axis] >= geometry["lower_m"]) & (xyz[axis] < geometry["upper_m"])
    if kind == "stl":
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        vtk.vtkSMPTools.Initialize(2)
        path = (base / geometry["file"]).resolve()
        if not path.is_file(): raise ValueError(f"Missing STL: {path}")
        if "scale_to_m" not in geometry: raise ValueError("STL requires explicit scale_to_m")
        scale = float(geometry["scale_to_m"])
        if scale <= 0: raise ValueError("STL scale must be positive")
        reader = vtk.vtkSTLReader(); reader.SetFileName(str(path)); reader.Update()
        surface = reader.GetOutput()
        if surface.GetNumberOfCells() == 0: raise ValueError("Empty STL")
        transform = vtk.vtkTransform(); transform.Scale(scale, scale, scale)
        filt = vtk.vtkTransformPolyDataFilter(); filt.SetInputData(surface); filt.SetTransform(transform); filt.Update()
        surface = filt.GetOutput()
        edges = vtk.vtkFeatureEdges(); edges.SetInputData(surface)
        edges.BoundaryEdgesOn(); edges.NonManifoldEdgesOn(); edges.FeatureEdgesOff(); edges.ManifoldEdgesOff(); edges.Update()
        if edges.GetOutput().GetNumberOfCells(): raise ValueError("STL must be closed and manifold")
        points = vtk.vtkPoints(); points.SetData(numpy_to_vtk(np.column_stack([x.ravel(order="F") for x in xyz]), deep=True))
        cloud = vtk.vtkPolyData(); cloud.SetPoints(points)
        select = vtk.vtkSelectEnclosedPoints(); select.SetInputData(cloud); select.SetSurfaceData(surface)
        select.SetTolerance(1e-9); select.Update()
        return vtk_to_numpy(select.GetOutput().GetPointData().GetArray("SelectedPoints")).astype(bool).reshape(xyz[0].shape, order="F")
    raise ValueError(f"Unsupported geometry: {kind}")


@dataclass
class Model:
    spec: dict
    edges: list
    labels: np.ndarray
    body_names: list
    body_materials: list
    volume: np.ndarray
    capacity: np.ndarray
    conductivity: np.ndarray
    fluid: np.ndarray
    rhocp: np.ndarray
    initial: np.ndarray
    row: np.ndarray
    col: np.ndarray
    g: np.ndarray
    bcdiag: np.ndarray
    source: np.ndarray
    boundaries: list
    internal: list
    audit: dict

    @property
    def shape(self): return tuple(len(x)-1 for x in self.edges)

    @property
    def n(self): return self.capacity.size


def build(spec, base=Path(".")):
    if spec.get("schema_version") != 1: raise ValueError("schema_version must be 1")
    if spec.get("units") != "SI": raise ValueError("Explicit SI units required")
    if spec.get("motion", "stationary") != "stationary":
        raise ValueError("Moving thermal geometry/enthalpy remapping is not yet implemented")
    if spec.get("coupling", "constant_property_forced") != "constant_property_forced":
        raise ValueError("Only constant-property forced-flow thermal coupling is implemented")
    mesh = spec["mesh"]
    if "edges_m" in mesh:
        edges = [np.asarray(e, dtype=float) for e in mesh["edges_m"]]
    else:
        edges = [np.linspace(a,b,int(n)+1) for a,b,n in zip(mesh["lower_m"],mesh["upper_m"],mesh["cells"])]
    if len(edges)!=3 or any(e.ndim!=1 or len(e)<2 or not np.isfinite(e).all() or np.any(np.diff(e)<=0) for e in edges):
        raise ValueError("Three strictly increasing finite coordinate arrays required")
    shape = tuple(len(e)-1 for e in edges)
    if np.prod(shape)>2_000_000: raise ValueError("Prototype preflight limit is 2 million cells")
    widths = [np.diff(e) for e in edges]
    xyz = np.meshgrid(*[(e[:-1]+e[1:])/2 for e in edges], indexing="ij")
    ids = np.arange(np.prod(shape)).reshape(shape, order="F")
    labels = np.zeros(shape, dtype=np.int32)
    background = spec["background"]
    names = [background["name"]]; materials = [background["material"]]
    for body in spec.get("bodies",[]):
        if body["name"] in names: raise ValueError("Duplicate body name")
        mask = inside(body["geometry"], xyz, Path(base))
        if not mask.any(): raise ValueError(f"Body {body['name']} has no resolved cells")
        if np.any(labels[mask]): raise ValueError("Bodies overlap; explicit partitioning is required")
        names.append(body["name"]); materials.append(body["material"]); labels[mask] = len(names)-1
    material_specs = spec["materials"]
    rho=[]; cp=[]; kval=[]; temp=[]; isfluid=[]; heat=[]
    for name in materials:
        mat = material_specs[name]
        if mat["phase"] not in ("solid","fluid"): raise ValueError("phase must be solid or fluid")
        values = [float(mat[k]) for k in ("rho_kg_m3","cp_J_kgK","k_W_mK","initial_K")]
        if not np.isfinite(values).all() or min(values)<=0: raise ValueError("Positive finite material values required")
        rho.append(values[0]);cp.append(values[1]);kval.append(values[2]);temp.append(values[3]);isfluid.append(mat["phase"]=="fluid")
        heat.append(float(mat.get("heat_source_W_m3",0)))
    flat = labels.ravel(order="F")
    volume = (widths[0][:,None,None]*widths[1][None,:,None]*widths[2][None,None,:]).ravel(order="F")
    rhocp = (np.asarray(rho)*np.asarray(cp))[flat]
    capacity = np.ascontiguousarray(rhocp*volume)
    conductivity = np.asarray(kval)[flat]
    fluid = np.asarray(isfluid)[flat]
    if fluid.any() and np.ptp(rhocp[fluid]) > 1e-12*rhocp[fluid].max():
        raise ValueError("v0.1 advection requires one constant fluid rho*cp")
    contacts={}
    for contact in spec.get("contacts",[]):
        pair = tuple(sorted(names.index(n) for n in contact["bodies"]))
        if len(pair)!=2 or pair[0]==pair[1] or pair in contacts: raise ValueError("Invalid or duplicate contact pair")
        resistance = float(contact["resistance_m2K_W"])
        if not np.isfinite(resistance) or resistance<0: raise ValueError("Contact resistance must be finite and nonnegative")
        if isfluid[pair[0]] or isfluid[pair[1]]: raise ValueError("Specified contact resistance requires two solid bodies")
        contacts[pair] = resistance
    used_contacts=set(); rows=[];cols=[];values=[];internal=[];contact_area={}
    for axis in range(3):
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        left,right=tuple(left),tuple(right)
        i,j=ids[left].ravel(order="F"),ids[right].ravel(order="F")
        reshape=[1,1,1];reshape[axis]=-1
        dl=np.broadcast_to((widths[axis][:-1]/2).reshape(reshape),ids[left].shape).ravel(order="F")
        dr=np.broadcast_to((widths[axis][1:]/2).reshape(reshape),ids[left].shape).ravel(order="F")
        area=volume[i]/np.broadcast_to(widths[axis][:-1].reshape(reshape),ids[left].shape).ravel(order="F")
        resistance=np.zeros(i.size)
        for pair,value in contacts.items():
            mask=((flat[i]==pair[0])&(flat[j]==pair[1]))|((flat[i]==pair[1])&(flat[j]==pair[0]))
            if mask.any(): used_contacts.add(pair)
            resistance[mask]=value
            contact_area[str(pair)]=contact_area.get(str(pair),0)+float(area[mask].sum())
        solid_contact=(flat[i]!=flat[j]) & ~fluid[i] & ~fluid[j]
        for a,b in set(zip(flat[i[solid_contact]].tolist(),flat[j[solid_contact]].tolist())):
            if tuple(sorted((a,b))) not in contacts:
                raise ValueError(f"Explicit contact resistance required for {names[a]} / {names[b]} (use 0 for perfect contact)")
        conductance=area/(dl/conductivity[i]+resistance+dr/conductivity[j])
        rows.extend([i,j]);cols.extend([j,i]);values.extend([conductance,conductance])
        internal.append({"axis":axis,"i":i,"j":j,"area":area,"g":conductance,"contact_R":resistance})
    if set(contacts)!=used_contacts: raise ValueError("Specified contact bodies do not touch on this mesh")
    adjacency=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(flat.size,flat.size)).tocsr()
    source=np.asarray(heat)[flat]*volume;bcdiag=np.zeros(flat.size);boundaries=[]
    bc_specs=spec["boundaries"]
    expected={f"{axis}{side}" for axis in "xyz" for side in ("min","max")}
    if set(bc_specs)!=expected: raise ValueError("Explicit thermal conditions required on all six domain faces")
    for axis,name in enumerate("xyz"):
        for side in (0,1):
            key=name+("min" if side==0 else "max");bc=bc_specs[key]
            sl=[slice(None)]*3;sl[axis]=0 if side==0 else -1;sl=tuple(sl)
            cell=ids[sl].ravel(order="F");area=volume[cell]/widths[axis][0 if side==0 else -1]
            half=widths[axis][0 if side==0 else -1]/2
            gb=np.zeros(cell.size);pb=np.zeros(cell.size);kind=bc["type"]
            if kind=="temperature":
                value=float(bc["temperature_K"])
                if value<=0: raise ValueError("Absolute boundary temperature must be positive")
                gb=area*conductivity[cell]/half;pb=gb*value
            elif kind=="heat_flux": pb=area*float(bc["inward_W_m2"])
            elif kind=="convection":
                h=float(bc["h_W_m2K"]);value=float(bc["ambient_K"])
                if h<=0 or value<=0: raise ValueError("Positive external h and ambient temperature required")
                gb=area/(half/conductivity[cell]+1/h);pb=gb*value
            elif kind not in ("adiabatic","advective"): raise ValueError(f"Unknown boundary {kind}")
            source[cell]+=pb;bcdiag[cell]+=gb
            if "inflow_K" in bc and float(bc["inflow_K"])<=0: raise ValueError("Invalid inflow temperature")
            boundaries.append({"key":key,"axis":axis,"side":side,"cell":cell,"area":area,"g":gb,"power":pb,"spec":bc})
    if not np.isfinite(source).all(): raise ValueError("Nonfinite source")
    geometry_hashes={b["name"]:hashlib.sha256((Path(base)/b["geometry"]["file"]).read_bytes()).hexdigest()
                     for b in spec.get("bodies",[]) if b["geometry"]["type"] in ("stl","cell_mask")}
    signature={"spec":spec,"geometry_sha256":geometry_hashes,"thermal_discretization_version":1}
    audit={"cells":int(flat.size),"thermal_geometry":"whole-cell Cartesian material interface; first-order curved geometry",
           "body_volumes_m3":{name:float(volume[flat==b].sum()) for b,name in enumerate(names)},
           "contact_face_areas_m2":contact_area,"materials_inferred":False,"geometry_sha256":geometry_hashes,
           "config_sha256":hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()}
    return Model(spec,edges,labels,names,materials,volume,capacity,conductivity,fluid,rhocp,np.asarray(temp)[flat].copy(),
                 adjacency.indptr.astype(np.int32),adjacency.indices.astype(np.int32),adjacency.data,
                 bcdiag,source,boundaries,internal,audit)


def advection(model,temp,velocities,divergence_tolerance=1e-6):
    """Return conservative explicit enthalpy power and a positivity CFL limit.

    Velocities are SI staggered face velocities, NOT cell-centred vectors.
    Reject inconsistent mass flux instead of hiding it with a temperature fix.
    """
    power=np.zeros(model.n);div=np.zeros(model.n);outgoing=np.zeros(model.n);through=np.zeros(model.n)
    blocked_max=0.;boundary_enthalpy=0.
    for axis,v in enumerate(velocities):
        expected=list(model.shape);expected[axis]+=1
        if v.shape!=tuple(expected) or not np.isfinite(v).all(): raise ValueError("Invalid staggered SI velocity array")
        sl=[slice(None)]*3;sl[axis]=slice(1,-1)
        face=model.internal[axis];i,j=face["i"],face["j"]
        q=v[tuple(sl)].ravel(order="F")*face["area"]
        allowed=model.fluid[i]&model.fluid[j]
        if (~allowed).any(): blocked_max=max(blocked_max,float(np.abs(q[~allowed]).max(initial=0)))
        q=np.where(allowed,q,0.)
        f=q*model.rhocp[i]*np.where(q>=0,temp[i],temp[j])
        np.add.at(power,i,-f);np.add.at(power,j,f)
        np.add.at(div,i,q);np.add.at(div,j,-q)
        np.add.at(through,i,abs(q));np.add.at(through,j,abs(q))
        np.add.at(outgoing,i,np.maximum(q,0));np.add.at(outgoing,j,np.maximum(-q,0))
    for face in model.boundaries:
        axis,side=face["axis"],face["side"];sl=[slice(None)]*3;sl[axis]=0 if side==0 else -1
        cell=face["cell"]
        q=velocities[axis][tuple(sl)].ravel(order="F")*face["area"]*(-1 if side==0 else 1)
        q=np.where(model.fluid[cell],q,0.)
        incoming=q<0
        if incoming.any() and "inflow_K" not in face["spec"]:
            raise ValueError(f"{face['key']} has inflow/backflow but no inflow_K")
        transported=np.where(incoming,float(face["spec"].get("inflow_K",0)),temp[cell])
        f=-q*model.rhocp[cell]*transported
        np.add.at(power,cell,f);boundary_enthalpy+=float(f.sum())
        np.add.at(div,cell,q);np.add.at(through,cell,abs(q));np.add.at(outgoing,cell,np.maximum(q,0))
    scale=max(float(through.max(initial=0)),1e-30)
    relative=float(np.abs(div).max(initial=0)/scale)
    if relative>divergence_tolerance:
        raise ValueError(f"Thermal face flux fails volume conservation: {relative:.3e} > {divergence_tolerance:.3e}")
    active=outgoing>0
    limit=float(np.min(model.volume[active]/outgoing[active])) if active.any() else float("inf")
    return power,limit,{"relative_volume_flux_defect":relative,"net_boundary_enthalpy_W":boundary_enthalpy,
                        "blocked_face_volume_flux_max_m3_s":blocked_max}


def benchmark_velocity(model,speed):
    """Prescribed plug velocity for verification ONLY; does not solve momentum."""
    velocity=[]
    fluid=model.fluid.reshape(model.shape,order="F")
    if np.any(fluid != fluid[0:1,:,:]): raise ValueError("Plug benchmark requires an x-invariant fluid cross-section")
    for axis in range(3):
        shape=list(model.shape);shape[axis]+=1;v=np.zeros(shape)
        if axis==0: v[:]=float(speed)*fluid[0:1,:,:]
        velocity.append(v)
    return velocity
