"""Explicit steady ideal-gas thermodynamics and native face-density contract."""
import numpy as np


def thermo(spec):
    t=spec['thermodynamics'];fluid=spec['thermal_model']['materials'][spec['thermal_model']['background']['material']]
    if t['equation_of_state']!='ideal_gas':raise ValueError('Only a single ideal gas is implemented')
    if np.any(np.asarray(t['gravity_m_s2'])!=0):raise ValueError('Buoyancy is not implemented in this forced-convection branch')
    for key in ['thermodynamic_pressure_Pa','gas_constant_J_kgK','dynamic_viscosity_Pa_s','inlet_temperature_K']:
        if not np.isfinite(t[key]) or t[key]<=0:raise ValueError('Positive finite thermodynamics required')
    cp=fluid['cp_J_kgK'];R=t['gas_constant_J_kgK']
    if cp<=R:raise ValueError('Ideal-gas cp must exceed R')
    rho=t['thermodynamic_pressure_Pa']/(R*t['inlet_temperature_K'])
    if not np.isclose(spec['fluid']['rho_kg_m3'],rho,rtol=1e-12):raise ValueError('Inlet density differs from EOS')
    if not np.isclose(spec['fluid']['nu_m2_s']*rho,t['dynamic_viscosity_Pa_s'],rtol=1e-12):raise ValueError('Molecular viscosity differs from EOS/reference inputs')
    if spec['thermal_model']['boundaries']['xmin']['inflow_K']!=t['inlet_temperature_K']:raise ValueError('Inlet thermal and density boundary differ')
    return rho,cp,cp/(cp-R)


def density_from_temperature(spec,model,temperature):
    t=spec['thermodynamics'];ref,_,_=thermo(spec)
    a=np.asarray(temperature).ravel(order='F')
    if a.size!=model.n or not np.isfinite(a).all() or a.min()<=0:raise ValueError('Invalid absolute temperature')
    density=np.full(model.n,ref)
    density[model.fluid]=t['thermodynamic_pressure_Pa']/(t['gas_constant_J_kgK']*a[model.fluid])
    return density


def face_densities(density,shape,inlet_density):
    """Must match lm_face in lica_lowmach_state.f90, including periodic z."""
    a=np.asarray(density).reshape(shape,order='F');faces=[]
    for axis in range(3):
        dims=list(shape);dims[axis]+=1;r=np.empty(dims)
        l=[slice(None)]*3;h=l.copy();m=l.copy();l[axis]=slice(None,-1);h[axis]=slice(1,None);m[axis]=slice(1,-1)
        r[tuple(m)]=.5*(a[tuple(l)]+a[tuple(h)])
        l[axis]=0;h[axis]=-1
        if axis==2:r[tuple(l)]=r[tuple(h)]=.5*(a[tuple(l)]+a[tuple(h)])
        else:r[tuple(l)]=a[tuple(l)];r[tuple(h)]=a[tuple(h)]
        if axis==0:r[tuple(l)]=inlet_density
        faces.append(r)
    return faces
