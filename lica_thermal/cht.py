"""Conservative CHT on computed, frozen native SST flow.

Fluid convection uses saved staggered faces, not reconstructed cell velocities.
Fluid/solid temperature is solved together. Constant properties imply no thermal
feedback to momentum. Shared whole-cell materials and planar-wall adapters are
supported; this does not implement sharp-interface or cut-cell IBM.
"""
from pathlib import Path
import hashlib
import json
import math
import struct
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix, diags
from .model import build


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_channel(run,require_steady=True):
    """Read a converged native application checkpoint with SI face velocities."""
    run = Path(run).resolve(); case = run/'case'; cfg = load(case/'case.json')
    result = load(case/'result.json')
    if (require_steady and not result['steady_converged']) or not result['execution_integrity_passed']:
        raise ValueError('CHT requires a completed native steady flow')
    if cfg['model'] != 'SST-2003m' or cfg['geometry']['type'] not in ('rectangular_channel','whole_cell_solid'):
        raise ValueError('Native SST channel or shared whole-cell solid adapter required')
    for name, digest in cfg['input_sha256'].items():
        if sha(case/name) != digest: raise ValueError(f'Flow input changed: {name}')
    for name, digest in cfg['compiled_source_sha256'].items():
        if sha(run/'build'/f'{name}.f90') != digest: raise ValueError(f'Flow source archive changed: {name}')
    nx, ny, nz = cfg['shape']; layout = cfg['checkpoint_build_layout']
    data = (case/'open_sst_checkpoint.bin').read_bytes()
    if data[:8] != b'SSTOPN01' or struct.unpack_from('<6q', data, 72) != tuple([nx,ny,nz]+layout):
        raise ValueError('Native checkpoint layout mismatch')
    signature = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    if data[8:72].decode() != signature: raise ValueError('Checkpoint case signature differs')
    step, clock = struct.unpack_from('<qd', data, 120)
    nv = math.prod(n+1 for n in layout); nc = nx*ny*nz
    if len(data) != 136+8*(3*nv+3*nc) or step != result['steps']:
        raise ValueError('Incomplete flow checkpoint')
    values = np.frombuffer(data, dtype='<f8', offset=136)
    if not np.isfinite(values).all(): raise ValueError('Nonfinite flow checkpoint')
    full = [values[a*nv:(a+1)*nv].reshape(tuple(n+1 for n in layout), order='F') for a in range(3)]
    faces = [full[0][1:nx+2,1:ny+1,1:nz+1]*.2,
             full[1][1:nx+1,1:ny+2,1:nz+1]*.2,
             full[2][1:nx+1,1:ny+1,1:nz+2]*.2]
    lines = (case/'grid.dat').read_text().splitlines()
    edges = [np.fromstring(lines[a+2], sep=' ')*.02 for a in range(3)]
    field = np.loadtxt(case/'open_sst_fields.csv', delimiter=',', skiprows=1).reshape(nx,ny,nz,11,order='F')
    for axis, face in enumerate(faces):
        lo=[slice(None)]*3; hi=lo.copy(); lo[axis]=slice(None,-1); hi[axis]=slice(1,None)
        if not np.allclose(.5*(face[tuple(lo)]+face[tuple(hi)]),field[...,3+axis],rtol=2e-13,atol=1e-13):
            raise ValueError('Checkpoint face velocities do not reproduce saved cell output')
    nut=field[...,10].copy()
    if not np.isfinite(nut).all() or nut.min()<0: raise ValueError('Invalid native eddy viscosity')
    return cfg,edges,faces,nut,dict(run=str(run),step=step,time_s=clock*.1,
        checkpoint_sha256=sha(case/'open_sst_checkpoint.bin'),fields_sha256=sha(case/'open_sst_fields.csv'),
        case_sha256=sha(case/'case.json'),velocity_origin='Solved native LICA staggered face velocities',
        thermal_feedback_to_momentum=False)


@dataclass
class ChannelCHT:
    model: object
    velocity: list
    nut: np.ndarray
    conduction: object
    transport: object
    advective_source: np.ndarray
    convective_boundary_diagonal: np.ndarray
    interface: dict
    cfl_s: float
    flow_record: dict
    audit: dict


def prepare(flow_run, spec):
    cfg,edges,faces,nut,record=native_channel(flow_run)
    if cfg['geometry']['type']!='rectangular_channel':
        raise ValueError('Planar wall appending requires an all-fluid rectangular channel')
    wall=spec['wall'];fluid=spec['fluid'];nx,ny,nz=cfg['shape']
    for key in ('cp_J_kgK','k_W_mK','initial_K','inlet_K','backflow_K','Pr_t'):
        if not math.isfinite(float(fluid[key])) or fluid[key]<=0: raise ValueError(f'Invalid fluid {key}')
    for key in ('thickness_m','rho_kg_m3','cp_J_kgK','k_W_mK','initial_K','outer_temperature_K'):
        if not math.isfinite(float(wall[key])) or wall[key]<=0: raise ValueError(f'Invalid wall {key}')
    ns=int(wall['cells'])
    if ns<1 or ns!=wall['cells']: raise ValueError('Positive integer wall cells required')
    rho=cfg['fluid']['rho_kg_m3'];cp=fluid['cp_J_kgK'];kfluid=fluid['k_W_mK']
    y0=edges[1][0];all_y=np.r_[np.linspace(y0-wall['thickness_m'],y0,ns+1)[:-1],edges[1]]
    lower=[edges[0][0],all_y[0],edges[2][0]];upper=[edges[0][-1],y0,edges[2][-1]]
    material=dict(schema_version=1,units='SI',name=spec['name'],motion='stationary',coupling='constant_property_forced',
        mesh=dict(edges_m=[edges[0].tolist(),all_y.tolist(),edges[2].tolist()]),
        background=dict(name='fluid',material='fluid'),
        bodies=[dict(name='wall',material='wall',geometry=dict(type='box',lower_m=lower,upper_m=upper))],
        materials=dict(fluid=dict(phase='fluid',rho_kg_m3=rho,cp_J_kgK=cp,k_W_mK=kfluid,initial_K=fluid['initial_K']),
                       wall=dict(phase='solid',**{k:wall[k] for k in ('rho_kg_m3','cp_J_kgK','k_W_mK','initial_K')})),
        contacts=[],boundaries=dict(xmin=dict(type='advective',inflow_K=fluid['inlet_K']),
            xmax=dict(type='advective',inflow_K=fluid['backflow_K']),ymin=dict(type='temperature',temperature_K=wall['outer_temperature_K']),
            ymax=dict(type='adiabatic'),zmin=dict(type='adiabatic'),zmax=dict(type='adiabatic')))
    model=build(material);shape=model.shape;ids=np.arange(model.n).reshape(shape,order='F')
    if not np.all(model.fluid.reshape(shape,order='F')[:,ns:,:]) or np.any(model.fluid.reshape(shape,order='F')[:,:ns,:]):
        raise ValueError('Thermal solid/fluid masks do not match native wall plane')
    velocity=[np.zeros((nx+1,ny+ns,nz)),np.zeros((nx,ny+ns+1,nz)),np.zeros((nx,ny+ns,nz+1))]
    velocity[0][:,ns:,:]=faces[0];velocity[1][:,ns:,:]=faces[1];velocity[2][:,ns:,:]=faces[2]
    global_nut=np.zeros(shape);global_nut[:,ns:,:]=nut
    return assemble(model,velocity,global_nut,rho,cp,fluid['Pr_t'],record,periodic_z=True,
                    geometry='Conforming planar wall and native fluid cells')


def assemble(model,velocity,global_nut,rho,cp,pr_t,record,*,periodic_z=False,geometry='Shared Cartesian material map',density_field=None,face_density=None):
    """Shared conservative thermal assembly for solved face fields and solid bodies.

    Contact resistance comes from model.build; fluid-solid faces use molecular
    wall diffusion. The caller must supply mass-conserving, impermeable faces.
    """
    shape=model.shape;ids=np.arange(model.n).reshape(shape,order='F')
    if rho<=0 or cp<=0 or pr_t<=0:raise ValueError('Positive thermal transport properties required')
    if global_nut.shape!=shape or not np.isfinite(global_nut).all() or global_nut.min()<0:
        raise ValueError('Invalid calculated eddy viscosity')
    if np.any(global_nut.ravel(order='F')[~model.fluid]!=0):raise ValueError('Solid eddy viscosity must be zero')
    for axis,v in enumerate(velocity):
        expected=list(shape);expected[axis]+=1
        if v.shape!=tuple(expected) or not np.isfinite(v).all():raise ValueError('Invalid staggered face field')
    mass_mode=density_field is not None
    local_rho=np.full(model.n,rho)
    if mass_mode:
        local_rho=np.asarray(density_field).ravel(order='F')
        if local_rho.size!=model.n or not np.isfinite(local_rho).all() or local_rho.min()<=0:raise ValueError('Invalid fluid density field')
        if face_density is None or len(face_density)!=3:raise ValueError('Mass-conservative thermal transport requires actual face densities')
        for v,r in zip(velocity,face_density):
            if r.shape!=v.shape or not np.isfinite(r).all() or r.min()<=0:raise ValueError('Invalid face density')
        model.capacity[model.fluid]=local_rho[model.fluid]*cp*model.volume[model.fluid]
    elif face_density is not None:raise ValueError('Face density requires a cell density field')
    flux_scale=1. if mass_mode else rho
    molecular=model.conductivity.copy();effective=molecular+local_rho*cp*global_nut.ravel(order='F')/pr_t
    grow=[];gcol=[];gvalue=[];arow=[];acol=[];avalue=[]
    div=np.zeros(model.n);through=np.zeros(model.n);outgoing=np.zeros(model.n)
    boundary_diag=np.zeros(model.n);adv_source=np.zeros(model.n);blocked=0.

    def diffusion(i,j,g):
        grow.extend([i,j]);gcol.extend([j,i]);gvalue.extend([g,g])

    def transport(i,j,q):
        nonlocal blocked
        allowed=model.fluid[i]&model.fluid[j]
        blocked=max(blocked,float(np.abs(q[~allowed]).max(initial=0)))
        q=np.where(allowed,q,0.)
        donor=np.where(q>=0,i,j);receiver=np.where(q>=0,j,i);rate=abs(q)*flux_scale*cp
        arow.extend([donor,receiver]);acol.extend([donor,donor]);avalue.extend([-rate,rate])
        np.add.at(div,i,q);np.add.at(div,j,-q)
        np.add.at(through,i,abs(q));np.add.at(through,j,abs(q));np.add.at(outgoing,donor,abs(q))

    interfaces=[]
    for axis,face in enumerate(model.internal):
        i,j,area=face['i'],face['j'],face['area'];h=np.diff(model.edges[axis])
        subshape=list(shape);subshape[axis]-=1;reshape=[1,1,1];reshape[axis]=-1
        dl=np.broadcast_to((h[:-1]/2).reshape(reshape),subshape).ravel(order='F')
        dr=np.broadcast_to((h[1:]/2).reshape(reshape),subshape).ravel(order='F')
        mixed=model.fluid[i]!=model.fluid[j]
        # Wall-face eddy diffusivity vanishes, matching the wall-resolved SST
        # scalar treatment. Fluid-fluid faces use k + rho*cp*nu_t/Pr_t.
        ki=np.where(mixed,molecular[i],effective[i]);kj=np.where(mixed,molecular[j],effective[j])
        g=area/(dl/ki+face['contact_R']+dr/kj);face['g']=g;diffusion(i,j,g)
        sl=[slice(None)]*3;sl[axis]=slice(1,-1)
        q=velocity[axis][tuple(sl)].ravel(order='F')*area
        if mass_mode:q=q*face_density[axis][tuple(sl)].ravel(order='F')
        transport(i,j,q)
        if mixed.any():
            left_solid=~model.fluid[i[mixed]]
            interfaces.append(dict(solid=np.where(left_solid,i[mixed],j[mixed]),
                fluid=np.where(left_solid,j[mixed],i[mixed]),g=g[mixed],area=area[mixed],
                axis=np.full(mixed.sum(),axis,dtype=int),
                solid_half_resistance=np.where(left_solid,dl[mixed]/ki[mixed],dr[mixed]/kj[mixed]),
                fluid_half_resistance=np.where(left_solid,dr[mixed]/kj[mixed],dl[mixed]/ki[mixed])))
    if not interfaces:raise ValueError('At least one fluid-solid interface is required')
    interface={key:np.concatenate([f[key] for f in interfaces]) for key in interfaces[0]}
    # Periodic z wraps both conduction and advection for fluid AND solid.
    if periodic_z:
        if not np.array_equal(model.labels[:,:,0],model.labels[:,:,-1]):
            raise ValueError('Periodic thermal seam requires matching body IDs')
        i=ids[:,:,-1].ravel(order='F');j=ids[:,:,0].ravel(order='F')
        area=(np.diff(model.edges[0])[:,None]*np.diff(model.edges[1])[None,:]).ravel(order='F')
        hz=np.diff(model.edges[2]);g=area/(hz[-1]/2/effective[i]+hz[0]/2/effective[j]);diffusion(i,j,g)
        if not np.allclose(velocity[2][:,:,0],velocity[2][:,:,-1],rtol=0,atol=1e-12): raise ValueError('Native periodic faces differ')
        q=velocity[2][:,:,0].ravel(order='F')*area
        if mass_mode:
            if not np.allclose(face_density[2][:,:,0],face_density[2][:,:,-1],rtol=0,atol=1e-12):raise ValueError('Periodic face densities differ')
            q=q*face_density[2][:,:,0].ravel(order='F')
        transport(i,j,q)
    for face in model.boundaries:
        axis,side=face['axis'],face['side']
        if axis==2 and periodic_z: continue
        sl=[slice(None)]*3;sl[axis]=0 if side==0 else -1
        cell=face['cell'];q=velocity[axis][tuple(sl)].ravel(order='F')*face['area']*(-1 if side==0 else 1)
        if mass_mode:q=q*face_density[axis][tuple(sl)].ravel(order='F')
        blocked=max(blocked,float(abs(q[~model.fluid[cell]]).max(initial=0)));q=np.where(model.fluid[cell],q,0.)
        if np.any(q<0) and 'inflow_K' not in face['spec']: raise ValueError('Missing thermal inflow/backflow temperature')
        rate=np.maximum(q,0)*flux_scale*cp;np.add.at(boundary_diag,cell,rate)
        np.add.at(adv_source,cell,np.maximum(-q,0)*flux_scale*cp*face['spec'].get('inflow_K',0.))
        np.add.at(div,cell,q);np.add.at(through,cell,abs(q));np.add.at(outgoing,cell,np.maximum(q,0))
    defect=float(abs(div).max()/max(through.max(),1e-30))
    if defect>1e-8 or blocked>1e-14: raise ValueError('Imported flow violates conservation or solid impermeability')
    adj=coo_matrix((np.concatenate(gvalue),(np.concatenate(grow),np.concatenate(gcol))),shape=(model.n,model.n)).tocsr()
    model.row=adj.indptr.astype(np.int32);model.col=adj.indices.astype(np.int32);model.g=adj.data.copy()
    conduction=diags(np.asarray(adj.sum(axis=1)).ravel()+model.bcdiag)-adj
    A=coo_matrix((np.concatenate(avalue),(np.concatenate(arow),np.concatenate(acol))),shape=(model.n,model.n)).tocsr()-diags(boundary_diag)
    active=outgoing>0;storage=model.volume*(local_rho if mass_mode else 1.)
    cfl=float(np.min(storage[active]/outgoing[active])) if active.any() else float('inf')
    audit=dict(relative_volume_flux_defect=defect,blocked_face_volume_flux_max_m3_s=blocked,
               cell_count=model.n,fluid_cells=int(model.fluid.sum()),solid_cells=int((~model.fluid).sum()),
               thermal_shape=list(shape),periodic_axis=2 if periodic_z else None,geometry=geometry,
               molecular_wall_face_diffusion=True,Pr_t=pr_t,nut_source=record.get('nut_source','Computed native SST field'),
               scalar_convection='Conservative first-order upwind',thermal_diffusion='Implicit finite-volume conductance, Fortran kernel',
               fluid_solid_contact='Ideal, zero areal contact resistance; single shared heat flux',
               coefficients_are_demonstration_inputs=True)
    if mass_mode:
        audit['relative_mass_flux_defect']=audit.pop('relative_volume_flux_defect')
        audit['blocked_face_mass_flux_max_kg_s']=audit.pop('blocked_face_volume_flux_max_m3_s')
        audit['density_coupling']='Steady EOS/mass/momentum/enthalpy outer iteration'
        audit['scalar_convection']='Conservative first-order upwind of cp*T with the pressure-corrected face mass flux'
    return ChannelCHT(model,velocity,global_nut,conduction.tocsr(),A.tocsr(),adv_source,boundary_diag,interface,cfl,record,audit)


def interface_report(problem,temp):
    f=problem.interface;s=f['solid'];i=f['fluid']
    q=f['g']*(temp[i]-temp[s]);flux=q/f['area']
    ts=temp[s]+flux*f['solid_half_resistance'];tf=temp[i]-flux*f['fluid_half_resistance']
    return dict(fluid_to_solid_W=float(q.sum()),solid_receives_W=float(q.sum()),fluid_receives_W=float(-q.sum()),
                interface_temperature_jump_max_K=float(abs(ts-tf).max()),
                interface_temperature_min_K=float(ts.min()),interface_temperature_max_K=float(ts.max()),
                interface_flux_W_m2=flux,interface_temperature_K=.5*(ts+tf))
