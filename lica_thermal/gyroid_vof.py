"""Optional passive PLIC transport on each accepted projected LICA timestep.

Local cold x coordinates are mirrored before transport. Gas density is for a
conservation diagnostic only. There is no two-way change to native momentum,
pressure or the single-water thermal model in this mode.
"""
import math
import numpy as np
from .vof import GeometricVOF, div, mixture_mass_flux
from .gyroid_exchanger import WATER
from .runner import atomic_json


class GyroidFront:
    def __init__(self,geometry,phase,kernel,pulse_s):
        if not np.isfinite(pulse_s) or pulse_s<=0:
            raise ValueError("Pulse duration must be positive")
        self.grid=GeometricVOF.gyroid(kernel,geometry,phase)
        self.phase=phase
        self.pulse=pulse_s
        self.alpha=np.zeros(geometry.shape)
        self.injected=self.discharged=0.
        self.count=0
        self.history=[]
        self.max_mass=self.max_balance=self.repair=0.
        self.cut=self.planes=self.flat=0
        self.courant=0.
        self.t=0.

    def advance(self,flux,dt):
        q=flux if self.phase==1 else [(-1 if k==0 else 1)*f[::-1] for k,f in enumerate(flux)]
        inv_time=self.grid.flow(q)
        end=self.t+dt
        if dt<=0 or not np.isfinite(dt) or end<=self.t:
            raise ValueError('Invalid VOF timestep')
        # Do not advance a second interval of a few clock ulps when a pulse
        # ends on a step boundary. Its mass change cannot be represented in
        # a nearly full cell. Preserve the full physical interval.
        tol=64*np.spacing(max(self.pulse,end))
        times=[self.t]
        if self.t+tol<self.pulse<end-tol:
            times.append(self.pulse)
        times.append(end)
        volume=self.grid.vol
        rho_l=WATER['rho_kg_m3']
        rho_g=1.18
        for begin,stop in zip(times,times[1:]):
            bc=np.zeros((3,2))
            bc[0,0]=float(self.phase==1 and begin+.5*(stop-begin)<self.pulse)
            sub=max(1,math.ceil((stop-begin)*inv_time/.44))
            if sub>256:
                raise RuntimeError('Cut Courant condition needs a smaller native dt')
            ds=(stop-begin)/sub
            for _ in range(sub):
                y,f,r=self.grid.advance(self.alpha,q,ds,inflow=bc,step=self.count)
                total=[v*ds for v in q]
                mix=mixture_mass_flux(f,total,rho_l,rho_g)
                err=(rho_l-rho_g)*volume*(y-self.alpha)+div(mix)
                scale=max(float(np.max(abs(v))) for v in total)*rho_l
                rel=float(np.max(abs(err)))/max(scale,1.e-300)
                self.max_mass=max(self.max_mass,rel)
                for k,l in enumerate(f):
                    for side,sign in ((0,-1),(-1,1)):
                        out=sign*l.take(side,axis=k)
                        self.injected+=float(np.maximum(-out,0.).sum())
                        self.discharged+=float(np.maximum(out,0.).sum())
                self.alpha=y
                self.count+=1
                self.planes+=r["plic"]
                self.cut+=r["cut_plic"]
                self.flat+=r["flat_donors"]
                self.repair+=r["roundoff_m3"]
                self.courant=max(self.courant,r['courant'])
                error=abs(r['liquid_m3']-self.injected+self.discharged)
                self.max_balance=max(self.max_balance,error)
                if rel>2.e-8 or error>1.e-9*max(self.injected,volume.sum()*1.e-8):
                    raise RuntimeError(f'VOF mixture or liquid residual: {rel}, {error}')
        self.t=end
        self.history.append(dict(t_s=end,stored_m3=r['liquid_m3'],injected_m3=self.injected,
                                 discharged_m3=self.discharged,substeps=self.count,
                                 mixed=int(np.sum((self.alpha>1.e-9)&(self.alpha<1.-1.e-9)))))
        return self.history[-1]

    def snapshot(self,directory,name,step):
        np.savez_compressed(directory/f'{name}_vof_{step:06d}.npz',alpha=self.alpha,
                            t_s=self.t,substeps=self.count,step=step)
        atomic_json(directory/f'{name}_vof.json',self.report())

    def report(self):
        return dict(passage=self.phase,mode='passive interface, frozen material properties',
                    mass_audit_densities_kg_m3=[WATER['rho_kg_m3'],1.18],
                    max_local_mass_relative=self.max_mass,max_liquid_balance_m3=self.max_balance,
                    total_roundoff_m3=self.repair,reconstructions=self.planes,
                    cut_reconstructions=self.cut,flat_fallbacks=self.flat,max_courant=self.courant,
                    alpha_min=float(self.alpha.min()),alpha_max=float(self.alpha.max()),
                    history=self.history)
