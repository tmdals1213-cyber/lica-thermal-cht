"""Spinning spherical support, sign reversal and simultaneous evaporation."""
import json,argparse
from pathlib import Path
import numpy as np
from lica_thermal.runner import atomic_json
from lica_thermal.vof_rotor import SpinningWall
from lica_thermal.vof_phase import AirWater,ThermoState,VentedPhaseChange
from .wetting import (support,drop,FLUID,SIGMA,WallAngle,ClosedTwoPhase,PLIC,
                      MovingMassProjection,extent)


def spin(k,pr,omega,steps,out,*,thermal=False,law=None):
    g,H=support(k,20,'sphere')
    a0=drop(g,H,'sphere',90.)
    w=WallAngle(g,90)
    rotor=SpinningWall(w,[.012,0,.012],[0,1,0],omega)
    flow=ClosedTwoPhase(g,pr,FLUID,[0,0,0],sigma=SIGMA,wetting=w,rotor=rotor,
                        max_vof_substeps=16,rheology=law)
    a=a0.copy()
    u=flow.zeros()
    if thermal:
        air=VentedPhaseChange(flow,AirWater(298.15,.4))
        state=ThermoState(a,u,flow.zeros(),np.full_like(a,298.15),np.full_like(a,air.inlet))
    hist=[]
    clock=0.
    origin=np.array([.012,0,.012])
    coords=(np.indices(g.shape).transpose(1,2,3,0)+.5)*g.dx-origin
    for it in range(steps):
        dt=flow.timestep(u,5.e-5 if thermal else .0002)
        if thermal:
            state,p,log=air.advance(state,dt,step=it)
            a,u=state.alpha,state.solenoidal
        else:
            a,u,p,log=flow.advance(a,u,dt,step=it)
        clock+=dt
        fields=state.velocity() if thermal else u
        packed=flow.stress.pack(fields)
        velocity=[]
        for d,(ar,v) in enumerate(zip(g.areas,fields)):
            def pair(q):
                return np.take(q,np.arange(g.shape[d]),axis=d)+np.take(q,np.arange(g.shape[d])+1,axis=d)
            den=pair(ar)
            velocity.append(np.divide(pair(v*ar),den,out=np.zeros_like(den),where=den>0))
        angular=float(np.sum(FLUID.rho_l*g.vol*a*(coords[...,2]*velocity[0]-coords[...,0]*velocity[2])))
        hist.append(dict(t_s=clock,liquid_angular_kg_m2_s=angular,rms_radius_mm=extent(g,a),**log))
    integrated=float(sum(v.get('transfer_kg',0.) for v in hist))
    error=float(abs(np.sum((a-a0)*g.vol)*FLUID.rho_l-integrated)/(FLUID.rho_l*np.sum(a0*g.vol)))
    if error>1.e-10 or omega*angular<0 or (omega and omega*hist[0]['rotor_torque_Nm']<=0):
        raise AssertionError('Volume or direction failed')
    suffix='wet' if thermal else str(int(omega))
    result=dict(omega=omega,steps=steps,t_s=clock,thermal=thermal,liquid_angular_kg_m2_s=angular,
                torque_Nm=hist[-1]['rotor_torque_Nm'],power_W=hist[-1]['rotor_power_W'],
                change_rms_mm=extent(g,a)-extent(g,a0),transfer_kg=integrated,
                volume_error=error,alpha_L1=float((abs(a-a0)*g.vol).sum()/(a0*g.vol).sum()))
    atomic_json(out/(suffix+'.json'),dict(result=result,history=hist))
    extra=dict(T=state.temperature,Y=state.vapor) if thermal else {}
    np.savez_compressed(out/(suffix+'.npz'),alpha=a,p=p,u=packed,**extra)
    print(result,flush=True)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    out=ap.parse_args().out
    out.mkdir(parents=True,exist_ok=False)
    k=PLIC('build/plic_002',2)
    pr=MovingMassProjection('build/moving_mass_002')
    rows=[spin(k,pr,s,24,out) for s in (35,-35,0)]
    rows.append(spin(k,pr,35,6,out,thermal=True))
    if not rows[-1]['transfer_kg']<0:
        raise AssertionError('Expected evaporation')
    atomic_json(out/'result.json',rows)


if __name__=='__main__':
    main()
