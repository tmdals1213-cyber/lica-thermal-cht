"""One-dimensional adiabatic laminar reference. Optional Cantera 3.2 dependency."""
from pathlib import Path
import json
import time
import hashlib
import numpy as np
import cantera as ct


def methane(phi=1.,temperature=300.,pressure=ct.one_atm):
    gas=ct.Solution('gri30.yaml')
    gas.TP=temperature,pressure
    gas.set_equivalence_ratio(phi,'CH4',{'O2':1.,'N2':3.76})
    return gas


def fields(flame,gas):
    a=flame.to_array()
    # Unscaled production in kmol per m^3 per s. Convert to kg for LICA.
    mass=a.net_production_rates*gas.molecular_weights
    y=flame.Y.T
    rho=flame.density
    flux=rho*flame.velocity
    x=flame.grid
    fuel=gas.species_index('CH4')
    consume=-np.trapezoid(mass[:,fuel],x)/(rho[0]*(y[0,fuel]-y[-1,fuel]))
    return dict(x_m=x,T_K=flame.T,Y=y,rho_kg_m3=rho,u_m_s=flame.velocity,
                k_W_mK=a.thermal_conductivity,cp_J_kgK=a.cp_mass,h_J_kg=a.enthalpy_mass,
                q_W_m3=flame.heat_release_rate,omega_kg_m3_s=mass,
                species=np.array(gas.species_names),P_Pa=flame.P,
                flux_kg_m2_s=flux,consumption_m_s=consume)


def summarize(f,Teq):
    mdot=f['flux_kg_m2_s']
    t=f['T_K']
    x=f['x_m']
    w=f['omega_kg_m3_s']
    return dict(points=len(x),speed_m_s=float(f['u_m_s'][0]),
                consumption_m_s=float(f['consumption_m_s']),unburned_K=float(t[0]),
                outlet_K=float(t[-1]),equilibrium_K=float(Teq),
                peak_heating_W_m3=float(max(f['q_W_m3'])),
                min_Y=float(f['Y'].min()),max_sum_Y_error=float(abs(f['Y'].sum(axis=1)-1.).max()),
                mass_flux_relative=float(abs(mdot/mdot[0]-1.).max()),
                max_reaction_mass_defect_kg_m3_s=float(abs(w.sum(axis=1)).max()),
                thermal_thickness_m=float((t.max()-t.min())/np.gradient(t,x).max()),
                min_interval_m=float(np.diff(x).min()),width_m=float(np.ptp(x)))


def solve(out,*,phi=1.,transport='unity-Lewis-number',levels=(.16,.08,.04),temperature=300.):
    """Refine one freely propagating flame successively. Preserve every solution."""
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    gas=methane(phi,temperature)
    state=gas.state.copy()
    gas.equilibrate('HP')
    eq=gas.T
    gas.state=state
    flame=ct.FreeFlame(gas,width=.04)
    flame.transport_model=transport
    start=time.perf_counter()
    report=dict(cantera=ct.__version__,mechanism=gas.source,species=gas.n_species,
                reactions=gas.n_reactions,pressure_Pa=gas.P,temperature_K=temperature,
                phi=phi,transport=transport,levels=[])
    for index,tol in enumerate(levels):
        flame.set_refine_criteria(ratio=3.,slope=tol,curve=tol)
        flame.solve(loglevel=0,auto=(index==0))
        if flame.transport_model!=transport:
            raise RuntimeError('Transport model changed')
        f=fields(flame,gas)
        if any(not np.isfinite(x).all() for name,x in f.items() if name!='species'):
            raise RuntimeError('Non-finite flame state')
        row=summarize(f,eq)
        if index:
            row['relative_speed_change']=abs(row['speed_m_s']/report['levels'][-1]['speed_m_s']-1.)
        path=out/('grid_%d.npz'%index)
        np.savez_compressed(path,**f)
        row.update(tolerance=tol,file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   elapsed_s=time.perf_counter()-start)
        report['levels'].append(row)
        print(transport,phi,index,row['points'],row['speed_m_s'],row['outlet_K'],
              row['consumption_m_s'],row['mass_flux_relative'],row['min_Y'],row['elapsed_s'],flush=True)
    report['passed']=bool(row['mass_flux_relative']<1.e-4 and row['max_sum_Y_error']<1.e-6 and
        row['min_Y']>-1.e-7 and row['unburned_K']<row['outlet_K'] and
        abs(row['consumption_m_s']/row['speed_m_s']-1.)<.03 and
        abs(row['outlet_K']-eq)<30. and row['max_reaction_mass_defect_kg_m3_s']<1.e-7 and
        len(levels)>=2 and row['relative_speed_change']<.02)
    with (out/'result.json').open('x') as file:
        json.dump(report,file,indent=2,allow_nan=False)
    return report
