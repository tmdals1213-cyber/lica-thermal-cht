"""Separated water passages and a shared conducting Gyroid sheet.

Constant-property hydrodynamics in two isolated passages is independent. The
cold native solve uses x'=L-x; exact face reflection joins both solved velocity
fields to ONE global fluid/solid energy problem. No assumed heat-transfer h.
"""
from pathlib import Path
from copy import deepcopy
import json
import numpy as np
from scipy.ndimage import label,generate_binary_structure
from .model import build,gyroid_field
from .runner import atomic_json
from .cht import sha

WATER=dict(phase='fluid',rho_kg_m3=995.7,cp_J_kgK=4180.,k_W_mK=.6144,initial_K=303.15)
STEEL=dict(phase='solid',rho_kg_m3=8000.,cp_J_kgK=500.,k_W_mK=15.,initial_K=303.15)
MU=.0007972


def make_geometry(n):
    if not isinstance(n,int) or n<12 or n%12:raise ValueError('Use 12, 24, 36, ... cells per period')
    period=.008;h=period/n;shell=period/12;length=3*period;span=period+2*shell
    shape=(3*n,7*n//6,7*n//6)
    if np.prod(shape)>2_000_000:raise ValueError('Initial case cell budget exceeded')
    edges=[np.linspace(0,L,m+1) for L,m in zip([length,span,span],shape)]
    c=[(e[1:]+e[:-1])/2 for e in edges];xyz=np.meshgrid(*c,indexing='ij')
    # Four-mm straight extensions keep both native opening stencils extruded.
    # The Gyroid is the same continuous phase function throughout the core.
    sampled=[np.clip(xyz[0],.004,.020),xyz[1],xyz[2]]
    g=dict(period_m=period,level_half_width=.65,lower_m=[.004,shell,shell],
           upper_m=[.020,shell+period,shell+period],origin_m=[.004,shell,shell])
    F=gyroid_field(g,sampled)
    aperture=(xyz[1]>=shell)&(xyz[1]<span-shell)&(xyz[2]>=shell)&(xyz[2]<span-shell)
    region=np.zeros(shape,dtype=np.uint8);region[aperture&(F>.65)]=1;region[aperture&(F<-.65)]=2
    audits={}
    for value,name in [(1,'hot'),(2,'cold')]:
        lab,count=label(region==value,generate_binary_structure(3,1))
        if count!=1:raise ValueError(f'{name}: expected one face-connected through passage, got {count}')
        if not (np.any(region[0]==value) and np.any(region[-1]==value)):raise ValueError('Passage lacks two ports')
        if not np.array_equal(region[0]==value,region[1]==value) or not np.array_equal(region[-1]==value,region[-2]==value):
            raise ValueError('Opening stencils are not extruded')
        audits[name]=dict(cells=int(np.sum(region==value)),components=count,
                         xmin_area_m2=float(np.sum(region[0]==value)*h*h),xmax_area_m2=float(np.sum(region[-1]==value)*h*h))
    for axis in range(3):
        a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
        r,s=region[tuple(a)],region[tuple(b)]
        if np.any(((r==1)&(s==2))|((r==2)&(s==1))):raise ValueError('Unresolved wall connects hot and cold cells')
    if any(np.any(v) for v in [region[:,0,:],region[:,-1,:],region[:,:,0],region[:,:,-1]]):
        raise ValueError('Outer enclosure has a fluid leak')
    _,solid_count=label(region==0,generate_binary_structure(3,1))
    if solid_count!=1:raise ValueError('Conducting wall and enclosure must be connected')
    audit=dict(shape=list(shape),cells=int(np.prod(shape)),spacing_m=h,cells_per_period=n,
        core_dimensions_m=[.016,.008,.008],domain_dimensions_m=[length,span,span],shell_thickness_m=shell,
        hot_cold_adjacent_faces=0,wall_components=solid_count,streams=audits,
        representation='Uniform nodal-Gyroid sheet abs(F)<=0.65 with an insulated solid enclosure; whole-cell surface',
        boundary='Hot enters xmin, cold enters xmax; two isolated passages, no bypass or shared inlet plenum',
        extensions='Straight extrusions from core cross-sections, 4 mm at each end; not manufactured manifolds')
    return edges,region,audit


def thermal_model(edges,maskfile):
    return dict(schema_version=1,units='SI',name='Two water passages and one shared conducting wall',
        mesh=dict(edges_m=[e.tolist() for e in edges]),background=dict(name='water',material='water'),
        bodies=[dict(name='wall',material='steel',geometry=dict(type='cell_mask',file=str(maskfile.resolve())))],
        contacts=[],materials=dict(water=deepcopy(WATER),steel=deepcopy(STEEL)),
        boundaries=dict(xmin=dict(type='advective',inflow_K=322.65),xmax=dict(type='advective',inflow_K=281.95),
                        ymin=dict(type='adiabatic'),ymax=dict(type='adiabatic'),zmin=dict(type='adiabatic'),zmax=dict(type='adiabatic')))


def prepare(folder,n=24,cpus=None):
    folder=Path(folder).resolve()
    cpus=list(range(16,24)) if cpus is None else cpus
    edges,region,audit=make_geometry(n);folder.mkdir(parents=True,exist_ok=False);masks={}
    arrays={'edges_'+a:e for a,e in zip('xyz',edges)}
    np.savez_compressed(folder/'regions.npz',region=region,**arrays)
    for name,solid in [('thermal',region==0),('hot',region!=1),('cold',(region!=2)[::-1])]:
        path=folder/(name+'_mask.npz');np.savez_compressed(path,solid_mask=solid,**arrays);masks[name]=path
    model=thermal_model(edges,masks['thermal']);build(model)
    atomic_json(folder/'thermal_model.json',model)
    flows={};mass=.0005
    for name,side in [('hot','xmin_area_m2'),('cold','xmax_area_m2')]:
        t=thermal_model(edges,masks[name]);t['name']=name+' passage native flow; excluded cells have no hydrodynamic DOFs'
        # This map is used ONLY for hydrodynamics. The final thermal model above
        # restores both water passages and the actual wall; no fictitious metal.
        U=mass/(WATER['rho_kg_m3']*audit['streams'][name][side])
        flows[name]=dict(schema_version=1,units='SI',name=name+' water flow',model='SST-2003m',density_coupling='constant',
            thermal_model=t,fluid=dict(rho_kg_m3=WATER['rho_kg_m3'],nu_m2_s=MU/WATER['rho_kg_m3']),
            inlet=dict(velocity_m_s=U,k_m2_s2=1.5*(.01*U)**2,omega_1_s=50.),
            solve=dict(mode='steady',dt_s=min(.001,.15*audit['spacing_m']/U),max_steps=20000,
                       change_tolerance=1e-7,stable_steps=20,minimum_steps=50,wall_seconds=43200),
            resources=dict(cpu_affinity=cpus,threads=len(cpus)),wall_distance_method='uniform_lattice')
        atomic_json(folder/(name+'_flow.json'),flows[name])
    atomic_json(folder/'geometry_audit.json',audit)
    study=dict(name='Counterflow water-water Gyroid exchanger',cells_per_period=n,
        hot_inlet_K=322.65,cold_inlet_K=281.95,mass_flow_each_kg_s=mass,
        fluid=dict(**WATER,dynamic_viscosity_Pa_s=MU,property_reference_C=30),solid=STEEL,
        resources=dict(cpu_affinity=cpus,threads=len(cpus),priority='below_normal',reserved_host_logical_cpus=[28,29,30,31]),
        property_source='https://enghandbook.com/thermodynamic-properties/water/',
        experimental_context='https://doi.org/10.3390/en18154134',
        scope='Assumed compact geometry with literature-inspired inlet temperatures; NOT a reproduction of the measured exchanger. Constant water properties at 30 C, incompressible, no phase change, no ideal-gas EOS. SST closure, adiabatic enclosure, whole-cell interfaces.',
        coupling='Two independent hydrodynamic solves for the fixed-property isolated passages; one coupled global energy system for both water streams and the common solid wall.',
        cold_transform="x'=L-x; u=-u', v=v', w=w'; all staggered faces reflected before joint thermal assembly")
    atomic_json(folder/'study.json',study)
    files=[p for p in folder.iterdir() if p.is_file()]
    atomic_json(folder/'manifest.json',dict(files={p.name:sha(p) for p in files}))
    return study,audit


def check_package(folder):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
    for name,value in manifest['files'].items():
        if sha(folder/name)!=value:raise ValueError('Prepared water exchanger input changed: '+name)


def reflect_faces(faces):
    return [-faces[0][::-1].copy(),faces[1][::-1].copy(),faces[2][::-1].copy()]


def combine_flows(region,hot_faces,cold_local_faces,hot_nut,cold_local_nut):
    cold_faces=reflect_faces(cold_local_faces)
    for phase,faces in [(1,hot_faces),(2,cold_faces)]:
        for axis,v in enumerate(faces):
            mask=np.zeros(v.shape,dtype=bool);a=[slice(None)]*3;b=a.copy();m=a.copy()
            a[axis]=slice(None,-1);b[axis]=slice(1,None);m[axis]=slice(1,-1)
            mask[tuple(m)]=(region[tuple(a)]==phase)&(region[tuple(b)]==phase)
            a[axis]=0;b[axis]=-1;mask[tuple(a)]=np.take(region==phase,0,axis=axis);mask[tuple(b)]=np.take(region==phase,-1,axis=axis)
            if np.max(abs(v[~mask]),initial=0)>1e-13:raise ValueError('Native velocity leaks outside its water passage')
    return [a+b for a,b in zip(hot_faces,cold_faces)],hot_nut+cold_local_nut[::-1]
