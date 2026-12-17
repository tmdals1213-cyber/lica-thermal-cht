"""Strict common input for the supported native steady low-Mach CHT path.

This compiles user geometry/material/boundary data to the existing solver case;
it does not introduce another flow or thermal solver. Unsupported keys are errors.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .model import build
from .lowmach import thermo


def keys(obj, required, optional=(), where='case'):
    if not isinstance(obj, dict):
        raise ValueError(f'{where}: an object is required')
    missing=set(required)-obj.keys(); extra=obj.keys()-set(required)-set(optional)
    if missing or extra:
        raise ValueError(f'{where}: missing {sorted(missing)}, unsupported {sorted(extra)}')


def number(value, where, positive=False, nonnegative=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not np.isfinite(value):
        raise ValueError(f'{where}: finite numeric value required')
    if positive and value<=0 or nonnegative and value<0 or integer and int(value)!=value:
        raise ValueError(f'{where}: invalid sign or integer value')
    return value


def vector(value, where):
    if not isinstance(value,list) or len(value)!=3:
        raise ValueError(f'{where}: exactly three coordinates required')
    for v in value: number(v,where)
    return np.asarray(value,dtype=float)


def geometry(g, base):
    kind=g.get('type')
    fields={'box':['lower_m','upper_m'], 'sphere':['centre_m','radius_m'],
            'cylinder':['axis','centre_m','radius_m','lower_m','upper_m'],
            'stl':['file','scale_to_m'],
            'gyroid_sheet':['lower_m','upper_m','origin_m','period_m','level_half_width']}
    if kind not in fields: raise ValueError(f'Unsupported surface function {kind}')
    keys(g,['type']+fields[kind],where='geometry')
    if kind=='gyroid_sheet':
        lo=vector(g['lower_m'],'gyroid lower');hi=vector(g['upper_m'],'gyroid upper')
        vector(g['origin_m'],'gyroid origin')
        number(g['period_m'],'gyroid period',positive=True)
        number(g['level_half_width'],'gyroid level half width',positive=True)
        if np.any(hi<=lo) or g['level_half_width']>=1.5:
            raise ValueError('Gyroid requires increasing bounds and level_half_width < 1.5')
        return
    if kind=='stl':
        number(g['scale_to_m'],'STL scale',positive=True)
        if not isinstance(g['file'],str): raise ValueError('STL file must be a path')
        p=(base/g['file']).resolve()
        if not p.is_file(): raise ValueError(f'Missing STL: {p}')
        g['file']=str(p)
        # model.build performs the existing closed/manifold STL checks.
        return
    if kind=='box':
        if np.any(vector(g['upper_m'],'upper')<=vector(g['lower_m'],'lower')):
            raise ValueError('Invalid box bounds')
    else:
        vector(g['centre_m'],'centre'); number(g['radius_m'],'radius',positive=True)
        if kind=='cylinder':
            number(g['axis'],'cylinder axis',integer=True)
            if g['axis'] not in (0,1,2): raise ValueError('Cylinder axis must be 0, 1 or 2')
            number(g['lower_m'],'cylinder lower');number(g['upper_m'],'cylinder upper')
            if g['upper_m']<=g['lower_m']: raise ValueError('Invalid cylinder bounds')


def topology(model):
    """Reject unrepresented/opening/seam configurations before native compilation."""
    shape=model.shape; fluid=model.fluid.reshape(shape,order='F'); labels=model.labels
    if not model.fluid.any() or model.fluid.all(): raise ValueError('Both fluid and solid cells are required')
    if not np.array_equal(labels[:,:,0],labels[:,:,-1]):
        raise ValueError('Periodic z seam requires identical body IDs on both sides')
    if not np.array_equal(fluid[0],fluid[1]) or not np.array_equal(fluid[-1],fluid[-2]):
        raise ValueError('Inlet/outlet fluid masks must be unchanged across two adjacent x planes')
    if not fluid[0].any() or not fluid[-1].any(): raise ValueError('Both x openings need fluid cells')
    # Include the periodic seam in connectivity. Every fluid component must have
    # an inlet and an outlet; sealed fluid pockets are outside this forced-flow API.
    ids=np.arange(model.n).reshape(shape,order='F'); rows=[]; cols=[]
    for face in model.internal:
        i,j=face['i'],face['j']; ok=model.fluid[i]&model.fluid[j]
        rows.extend(i[ok]);cols.extend(j[ok])
    i=ids[:,:,-1].ravel();j=ids[:,:,0].ravel();ok=model.fluid[i]&model.fluid[j]
    rows.extend(i[ok]);cols.extend(j[ok])
    graph=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(model.n,model.n)).tocsr()
    _,components=connected_components(graph,directed=False)
    active=set(components[model.fluid].tolist())
    for side in (0,-1):
        if set(components[ids[side][fluid[side]]].tolist())!=active:
            raise ValueError('Every fluid component must connect to both inlet and outlet')
    return dict(fluid_components=len(active),periodic_seam_body_ids_match=True,
                inlet_outlet_masks_extruded_two_planes=True)


def compile_case(data, base=Path('.')):
    """Return solver-compatible input and preflight receipt; never launches jobs."""
    data=deepcopy(data);base=Path(base)
    keys(data,['case_version','units','name','physics','mesh','materials','geometry','boundaries','solve','coupling'])
    if data['case_version']!=1 or data['units']!='SI' or not isinstance(data['name'],str):
        raise ValueError('Case version 1, SI units and a name are required')
    p=data['physics']
    keys(p,['mode','turbulence','density','geometry','gravity_m_s2','thermodynamic_pressure_Pa','Pr_t'],where='physics')
    if (p['mode'],p['turbulence'],p['density'],p['geometry'])!=('steady','SST-2003m','ideal_gas_low_mach','stationary_whole_cell'):
        raise ValueError('Supported physics: steady SST-2003m, ideal_gas_low_mach, stationary_whole_cell')
    if np.any(vector(p['gravity_m_s2'],'gravity')!=0): raise ValueError('Gravity/buoyancy is not implemented')
    number(p['thermodynamic_pressure_Pa'],'thermodynamic pressure',positive=True)
    if p['Pr_t']!=.9: raise ValueError('This low-Mach driver currently fixes Pr_t = 0.9')
    mesh=data['mesh']
    if set(mesh)=={'edges_m'}:
        edges=[np.asarray(e,dtype=float) for e in mesh['edges_m']]
    else:
        keys(mesh,['lower_m','upper_m','cells'],where='mesh')
        lo=vector(mesh['lower_m'],'mesh lower');hi=vector(mesh['upper_m'],'mesh upper')
        cells=vector(mesh['cells'],'mesh cells')
        if np.any(hi<=lo): raise ValueError('Increasing mesh bounds required')
        for n in cells: number(float(n),'mesh cells',positive=True,integer=True)
        if np.prod(cells)>2_000_000: raise ValueError('Prototype limit: 2 million cells')
        edges=[np.linspace(a,b,int(n)+1) for a,b,n in zip(lo,hi,cells)]
    if len(edges)!=3: raise ValueError('Exactly three mesh axes required')
    for e in edges:
        if e.ndim!=1 or len(e)<5 or not np.isfinite(e).all() or np.any(np.diff(e)<=0):
            raise ValueError('At least four positive-width finite cells per axis required')
        h=np.diff(e)
        if not np.allclose(h,h[0],rtol=1e-12,atol=1e-16): raise ValueError('Uniform spacing within each axis required')
    if (len(edges[1])-1)%2: raise ValueError('Native grid requires even Ny')
    if np.prod([len(e)-1 for e in edges])>2_000_000: raise ValueError('Prototype limit: 2 million cells')
    g=data['geometry'];keys(g,['background','bodies','contacts'],where='geometry')
    keys(g['background'],['name','material'],where='background')
    mats=data['materials'];used={g['background']['material']}
    for body in g['bodies']:
        keys(body,['name','material','geometry'],where='body')
        used.add(body['material']);geometry(body['geometry'],base)
    if set(mats)!=used: raise ValueError('Every named material must be defined and used')
    fluid_name=g['background']['material'];fm=mats[fluid_name]
    for name,mat in mats.items():
        required=['phase','cp_J_kgK','k_W_mK','initial_K']
        required+=['gas_constant_J_kgK','dynamic_viscosity_Pa_s'] if name==fluid_name else ['rho_kg_m3']
        keys(mat,required,['heat_source_W_m3'],where=f'material {name}')
        if mat['phase']!=('fluid' if name==fluid_name else 'solid'):
            raise ValueError('Exactly one fluid background and solid bodies are supported')
        for key in required:
            if key!='phase': number(mat[key],f'{name}.{key}',positive=True)
        number(mat.get('heat_source_W_m3',0),f'{name}.heat_source_W_m3')
    if any(b['material']==fluid_name for b in g['bodies']): raise ValueError('All explicit bodies must be solid')
    for c in g['contacts']:
        keys(c,['bodies','resistance_m2K_W'],where='contact')
        if not isinstance(c['bodies'],list) or len(c['bodies'])!=2: raise ValueError('Contact requires two body names')
        number(c['resistance_m2K_W'],'contact resistance',nonnegative=True)
    b=data['boundaries'];keys(b,[a+s for a in 'xyz' for s in ('min','max')],where='boundaries')
    thermal={};inlet=None
    for face,bc in b.items():
        keys(bc,['flow','thermal'],where=f'boundary {face}')
        flow=bc['flow'];t=bc['thermal']
        if face=='xmin':
            keys(flow,['type','velocity_m_s','k_m2_s2','omega_1_s'],where='inlet')
            if flow['type']!='velocity_inlet': raise ValueError('xmin requires velocity_inlet')
            inlet={k:flow[k] for k in ('velocity_m_s','k_m2_s2','omega_1_s')}
            for k,v in inlet.items():number(v,k,positive=True)
        else:
            keys(flow,['type'],where=f'{face} flow')
            expected='convective_outlet' if face=='xmax' else 'no_slip' if face[0]=='y' else 'periodic'
            if flow['type']!=expected: raise ValueError(f'{face} flow requires {expected}')
        if face[0]=='x':
            required=['type','inflow_K'] if face=='xmin' else ['type']
            keys(t,required,where=f'{face} thermal')
            if t['type']!='advective': raise ValueError('x thermal boundaries must be advective')
            if face=='xmin': number(t['inflow_K'],'inlet temperature',positive=True)
            thermal[face]=deepcopy(t)
        elif face[0]=='z':
            keys(t,['type'],where=f'{face} thermal')
            if t['type']!='periodic': raise ValueError('z thermal boundaries must be periodic')
            # No external heat source; assemble(periodic_z=True) joins these faces.
            thermal[face]={'type':'adiabatic'}
        else:
            kinds={'adiabatic':[], 'temperature':['temperature_K'], 'heat_flux':['inward_W_m2'],
                   'convection':['h_W_m2K','ambient_K']}
            if t.get('type') not in kinds: raise ValueError('Unsupported wall thermal boundary')
            keys(t,['type']+kinds[t['type']],where=f'{face} thermal')
            for k in kinds[t['type']]:number(t[k],k,positive=k!='inward_W_m2')
            thermal[face]=deepcopy(t)
    tin=thermal['xmin']['inflow_K'];rho=p['thermodynamic_pressure_Pa']/(fm['gas_constant_J_kgK']*tin)
    # The legacy scalar input requires an outlet fallback; runtime rejects actual
    # low-Mach outlet backflow before energy assembly. This is not a supported BC.
    thermal['xmax']['inflow_K']=tin
    legacy_mats=deepcopy(mats)
    legacy_mats[fluid_name]={k:v for k,v in fm.items() if k not in ('gas_constant_J_kgK','dynamic_viscosity_Pa_s')}
    legacy_mats[fluid_name]['rho_kg_m3']=rho
    solve=data['solve']
    keys(solve,['dt_s','max_steps','change_tolerance','stable_steps','minimum_steps','wall_seconds'],where='solve')
    for key,v in solve.items():number(v,key,positive=True,integer=key in ('max_steps','stable_steps','minimum_steps'))
    if solve['minimum_steps']>solve['max_steps']: raise ValueError('minimum_steps exceeds max_steps')
    c=data['coupling'];keys(c,['max_outer_iterations','density_relaxation','density_relative_tolerance','temperature_tolerance_K'],['algorithm','inner_steps'],where='coupling')
    algorithm=c.get('algorithm','nested_converged')
    if algorithm not in ('nested_converged','segregated'):raise ValueError('Unknown steady coupling algorithm')
    for key,v in c.items():
        if key!='algorithm':number(v,key,positive=True,integer=key in ('max_outer_iterations','inner_steps'))
    if algorithm=='segregated' and ('inner_steps' not in c or c['inner_steps']<solve['minimum_steps']+solve['stable_steps']):
        raise ValueError('Segregated inner_steps must cover minimum_steps plus stable_steps')
    if algorithm!='segregated' and 'inner_steps' in c:raise ValueError('inner_steps requires segregated coupling')
    if c['density_relaxation']>1: raise ValueError('Density relaxation must be <= 1')
    thermal_model=dict(schema_version=1,units='SI',name=data['name'],mesh={'edges_m':[e.tolist() for e in edges]},
        background=g['background'],bodies=g['bodies'],contacts=g['contacts'],materials=legacy_mats,boundaries=thermal)
    model=build(thermal_model,base);topo=topology(model)
    spec=dict(schema_version=1,units='SI',name=data['name'],model='SST-2003m',density_coupling='steady_low_mach',
        thermal_model=thermal_model,fluid=dict(rho_kg_m3=rho,nu_m2_s=fm['dynamic_viscosity_Pa_s']/rho),inlet=inlet,
        solve=dict(mode='steady',**solve),coupling=c,thermodynamics=dict(equation_of_state='ideal_gas',
            thermodynamic_pressure_Pa=p['thermodynamic_pressure_Pa'],gas_constant_J_kgK=fm['gas_constant_J_kgK'],
            dynamic_viscosity_Pa_s=fm['dynamic_viscosity_Pa_s'],inlet_temperature_K=tin,gravity_m_s2=[0,0,0]),
        input_interface=dict(version=1,geometry_sha256=model.audit['geometry_sha256'],
            periodic_thermal_faces=['zmin','zmax'],outlet_backflow='rejected at runtime'))
    thermo(spec)
    audit=dict(passed=True,shape=list(model.shape),fluid_cells=int(model.fluid.sum()),solid_cells=int((~model.fluid).sum()),
        body_names=model.body_names,body_volumes_m3=model.audit['body_volumes_m3'],
        contact_face_areas_m2=model.audit['contact_face_areas_m2'],inlet_density_kg_m3=rho,**topo,
        scope='Steady original-LICA low-Mach SST/CHT, whole-cell surfaces, one ideal gas, x inlet/outlet, y stationary walls, z periodic; no gravity or physical transient')
    return spec,audit


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_package(folder):
    folder=Path(folder).resolve();manifest=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    for name,value in manifest['files_sha256'].items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder) or digest(p)!=value: raise ValueError(f'Prepared input changed: {name}')
    return manifest
