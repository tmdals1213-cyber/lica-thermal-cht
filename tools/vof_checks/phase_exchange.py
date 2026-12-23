"""Curved duct pool, saturation null test and evaporating cap on an immersed sphere."""
import argparse,time,os
from pathlib import Path
import numpy as np
from lica_thermal.runner import atomic_json
from lica_thermal.vof_phase import AirWater,VentedPhaseChange,ThermoState
from lica_thermal.wet_surface import vapor_fraction
from lica_thermal.vof_wetting import embedded_grid,WallAngle
from .wetting import FLUID,SIGMA,support,drop,PLIC,ClosedTwoPhase,MovingMassProjection


def duct(k,n=10):
    i,j,z=np.indices((n+1,)*3)
    level=(.387*n)**2-(i-n/2)**2-(z-n/2)**2
    return embedded_grid(k,level,.010/n)


def check(k,pr,name,out,steps):
    cap=name=='curved_drop'
    if cap:
        g,H=support(k,20,'sphere')
        a=drop(g,H,'sphere',90)
    else:
        g=duct(k)
        a=g.active*np.clip(3.45-np.indices(g.shape)[1],0.,1.)
    rh={'evaporation':.3,'condensation':.8,'saturation':1.,'curved_drop':.4}[name]
    liquid_K=282. if name=='condensation' else 298.15
    dt=5.e-5 if cap else .00025
    f=ClosedTwoPhase(g,pr,FLUID,[0,0,0],max_vof_substeps=16,
                     wetting=WallAngle(g,90.) if cap else None,sigma=SIGMA if cap else 0.)
    solver=VentedPhaseChange(f,AirWater(298.15,rh))
    state=ThermoState(a.copy(),f.zeros(),f.zeros(),np.where(a>0,liquid_K,298.15),
                      np.full_like(a,solver.inlet))
    initial=state.temperature.copy()
    w=(a>1.e-7)&(a<1.-1.e-7)
    rows=[]
    for it in range(steps):
        state,p,r=solver.advance(state,dt,step=it)
        rows.append(dict(t_s=dt*(it+1),**r))
    total=lambda key:sum(r[key] for r in rows)
    dm=total('transfer_kg')
    delta=float(((state.alpha-a)*g.vol).sum()*FLUID.rho_l)
    dT=float(np.average((state.temperature-initial)[w],weights=g.vol[w]))
    gas0=g.vol*(1-a)*FLUID.rho_g
    gas1=g.vol*(1-state.alpha)*FLUID.rho_g
    water=delta+float(np.sum(gas1*state.vapor-gas0*solver.inlet))+total('vapor_out_kg')
    result=dict(name=name,steps=steps,dt_s=dt,elapsed_sim_s=steps*dt,initial_liquid_K=liquid_K,
                inlet_RH=rh,transfer_kg=dm,integrated_liquid_change_kg=delta,wet_temperature_change_K=dT,
                area_m2=rows[0]['area_m2'],latent_J=total('latent_J'),net_vent_m3=total('vent_m3'),
                gas_expansion_m3=total('expansion_m3'),net_water_defect_kg=water,
                max_expansion_residual=max(r['volume_source_residual'] for r in rows),
                net_energy_defect_J=total('energy_defect_J'))
    if not cap:
        result['area_error']=abs(result['area_m2']/g.areas[1][:,3,:].sum()-1.)
        assert result['area_error']<1.e-8
    if name=='saturation':
        assert max(abs(dm),abs(delta))<1.e-16 and abs(dT)<1.e-8
    else:
        sign=1 if name=='condensation' else -1
        assert min(dm*sign,dT*sign,-total('vent_m3')*sign)>0
        assert max(abs(water),abs(dm-delta))<abs(dm)*1.e-5
        assert abs(result['net_energy_defect_J'])<abs(total('latent_J'))*1.e-5
    atomic_json(out/(name+'.json'),dict(result=result,history=rows))
    np.savez_compressed(out/(name+'.npz'),a0=a,alpha=state.alpha,T0=initial,T=state.temperature,
                        Y=state.vapor,p=p,vol=g.vol,**{f'u{d}':v for d,v in enumerate(state.velocity())})
    print(name,dm,dT,water,flush=True)
    return result


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--out',type=Path,required=True)
    out=arg.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    r=[]
    for name,steps in [('evaporation',24),('condensation',24),('saturation',4),('curved_drop',6)]:
        r.append(check(k,pr,name,out,steps))
    atomic_json(out/'result.json',r)


if __name__=='__main__':
    main()
