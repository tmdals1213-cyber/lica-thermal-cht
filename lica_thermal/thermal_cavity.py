"""Boussinesq cavity on the coupled LICA Thermal MAC operators.

Temperature is advected with the accepted face flux and diffused implicitly.
Two prescribed temperatures on x-normal walls, other walls insulated.
"""
import numpy as np
from .vof_flow import interior
from .vof_phase import implicit_scalar


class ThermalCavity:
    def __init__(self,flow,diffusivity,beta,wall_K):
        if (not np.isfinite([diffusivity,beta,*wall_K]).all() or diffusivity<=0
                or beta<0 or len(wall_K)!=2 or min(wall_K)<=0 or flow.sigma):
            raise ValueError('Single phase, positive properties and two wall temperatures required')
        self.flow=flow
        self.beta=beta
        self.wall=np.array(wall_K,dtype=float)
        self.reference=float(self.wall.mean())
        g=flow.grid
        self.fill=g.active.astype(float)
        self.pressure=np.zeros_like(g.vol)
        self.k=[]
        self.sink=np.zeros(g.shape)
        self.rhs=np.zeros(g.shape)
        for d,ar in enumerate(g.areas):
            k=np.zeros_like(ar)
            s=interior(d)
            k[s]=diffusivity*ar[s]/g.dx[d]
            self.k.append(k)
        for i,temp in zip((0,-1),self.wall):
            self.sink[i]=2*diffusivity*g.areas[0][i]/g.dx[0]
            self.rhs[i]=self.sink[i]*(temp-self.reference)

    def advance(self,T,u,dt,*,step):
        g=self.flow.grid
        if T.shape!=g.shape or not np.isfinite(T).all() or T.min()<=0:
            raise ValueError('Positive finite temperature required')
        q=self.flow.flux(u)
        th=T-self.reference
        x,external=implicit_scalar(th,g.vol,g.vol,[dt*f for f in q],
                          [dt*k for k in self.k],0.,dt*self.rhs,dt*self.sink)
        heated=float(np.sum(self.rhs[0]-self.sink[0]*x[0]))
        cooled=float(np.sum(self.sink[-1]*x[-1]-self.rhs[-1]))
        err=float(np.sum(g.vol*(x-th))-dt*(heated-cooled))
        _,v,p,log=self.flow.advance(self.fill,u,dt,step=step,buoyancy=-self.beta*x,
                                    pressure_guess=self.pressure)
        self.pressure=p.copy()
        log.update(heat_in_K_m3_s=heated,heat_out_K_m3_s=cooled,
                   thermal_residual_K_m3=err)
        return x+self.reference,v,p,log
