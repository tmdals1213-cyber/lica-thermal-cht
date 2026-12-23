"""Planar adiabatic flame in a Lagrangian mass coordinate, unit cross-section.

Cantera supplies homogeneous constant-pressure chemistry, thermodynamics and
conductivity. LICA's material and species operators diffuse h (including
formation enthalpies) and Y at Le=1. There is no separate heat-release source
in h. Cell mass is fixed, width follows m/rho. Ends have zero diffusive flux.
This is a 1-D reacting column, not a multidimensional pressure solver.
"""
import numpy as np
import cantera as ct
from .material_scalar import material_scalar_step
from .species import moving_species_step


def fractions(y):
    if not np.isfinite(y).all() or y.min() < -1.e-9 or abs(y.sum(axis=-1)-1.).max()>1.e-7:
        raise ValueError('Invalid species mass fractions')
    nonnegative=np.maximum(y,0.)
    return nonnegative/nonnegative.sum(axis=-1,keepdims=True)


def exchange_step(values,mass,conductance,dt,*,species):
    """Parallel passive columns, one shared conservative operator per step."""
    n,c=values.shape
    shape=(1,n,c,1)
    m=np.broadcast_to(mass[:,None],(n,c)).reshape(shape)
    flux=[np.zeros((1,n+1,c,1)),np.zeros((1,n,c+1,1)),np.zeros((1,n,c,2))]
    i=np.arange((n-1)*c)
    links=(i,i+c,np.repeat(conductance,c))
    if species:
        z,log=moving_species_step(values.reshape(shape),m,m,flux,dt,
            inflow=np.full((1,3,2),np.nan),exchange=links)
        return z.reshape(n,c),log['defect_kg']
    # With fixed cell masses a uniform enthalpy offset cancels exactly.
    base=float(values.min())-1.e5
    z,log=material_scalar_step((values-base).reshape(shape),m,m,flux,np.ones(1),dt,
        exchange=links,reference_value=1.e5)
    return z.reshape(n,c)+base,log['balance_defect']


class FlameColumn:
    def __init__(self,gas,temperature,y,pressure,mass):
        self.gas=gas
        self.P=float(pressure)
        self.mass=np.asarray(mass,float).copy()
        self.T=np.asarray(temperature,float).copy()
        self.Y=fractions(np.asarray(y,float))
        if (self.mass.ndim!=1 or len(self.mass)<2 or self.T.shape!=self.mass.shape or
                self.Y.shape!=(len(self.mass),gas.n_species) or not np.isfinite(self.P) or self.P<=0.
                or not np.isfinite([self.T,self.mass]).all() or min(self.T.min(),self.mass.min())<=0.):
            raise ValueError('Invalid reacting column')
        self.time=0.
        self.states=ct.SolutionArray(gas,len(self.mass))
        self._update()
        self.gas.TPY=self.T[0],self.P,self.Y[0]
        self.reactor=ct.IdealGasConstPressureReactor(gas,clone=True,energy='on')
        self.network=ct.ReactorNet([self.reactor])
        self.network.rtol=1.e-9
        self.network.atol=1.e-17
        self.fuel=gas.species_index('CH4')
        self.element_matrix=np.array([[gas.n_atoms(k,e)*gas.atomic_weights[e]/gas.molecular_weights[k]
                         for e in range(gas.n_elements)] for k in range(gas.n_species)])
        self._initial_fuel=float(self.mass@self.Y[:,self.fuel])
        self._burn_scale=float(self.states.density[0]*(self.Y[0,self.fuel]-self.Y[-1,self.fuel]))
        if self._burn_scale<=0.:
            raise ValueError('Expected fresh to burned methane flame')
        self._atoms=self.mass@self.Y@self.element_matrix
        self._h=float(self.mass@self.states.enthalpy_mass)

    @classmethod
    def from_reference(cls,archive):
        with np.load(archive,allow_pickle=False) as a:
            g=ct.Solution('gri30.yaml')
            if list(a['species'])!=g.species_names:
                raise ValueError('Species order mismatch')
            x=a['x_m']
            if np.any(np.diff(x)<=0.):
                raise ValueError('Nonmonotone flame grid')
            edge=np.r_[x[0],.5*(x[1:]+x[:-1]),x[-1]]
            return cls(g,a['T_K'],a['Y'],float(a['P_Pa']),np.diff(edge)*a['rho_kg_m3'])

    def _update(self):
        self.states.TPY=self.T,self.P,self.Y

    def diffuse(self,dt):
        self._update()
        s=self.states
        w=self.mass/s.density
        # rho*D = lambda/cp for all species and enthalpy at unit Lewis number.
        resistance=.5*w*s.cp_mass/s.thermal_conductivity
        g=1./(resistance[1:]+resistance[:-1])
        y,ym=exchange_step(self.Y,self.mass,g,dt,species=True)
        h,hm=exchange_step(s.enthalpy_mass[:,None],self.mass,g,dt,species=False)
        self.Y=fractions(y)
        s.HPY=h[:,0],self.P,self.Y
        self.T=s.T.copy()
        return float(ym),float(hm)

    def react(self,dt):
        """Independent CVODES initial value problems. No temperature clipping."""
        r,net=self.reactor,self.network
        t=np.empty_like(self.T)
        y=np.empty_like(self.Y)
        for i in range(len(t)):
            r.phase.TPY=self.T[i],self.P,self.Y[i]
            r.syncState()
            net.initial_time=0.
            net.reinitialize()
            net.advance(dt)
            t[i]=r.T
            y[i]=r.phase.Y
        self.T=t
        self.Y=fractions(y)
        self._update()

    def step(self,dt):
        if not np.isfinite(dt) or dt<=0.:
            raise ValueError('A positive timestep is required')
        self.diffuse(.5*dt)
        self.react(dt)
        self.diffuse(.5*dt)
        self._update()
        self.time+=dt
        return self.diagnostics()

    def diagnostics(self):
        s=self.states
        m=self.mass
        d=m/s.density
        fuel_rate=s.net_production_rates[:,self.fuel]*self.gas.molecular_weights[self.fuel]
        return dict(time_s=self.time,consumption_m_s=float(-d@fuel_rate/self._burn_scale),
            mean_consumption_m_s=(float((self._initial_fuel-m@self.Y[:,self.fuel])/
                                (self.time*self._burn_scale)) if self.time else None),
            width_m=float(d.sum()),min_Y=float(self.Y.min()),sum_Y=float(abs(self.Y.sum(axis=1)-1.).max()),
            max_T_K=float(max(self.T)),min_T_K=float(min(self.T)),
            peak_heating_W_m3=float(s.heat_release_rate.max()),
            element_mass_relative=float(abs(m@self.Y@self.element_matrix-self._atoms).max()/m.sum()),
            enthalpy_defect_J_m2=float(m@s.enthalpy_mass-self._h))

    def save(self,path):
        s=self.states
        w=self.mass/s.density
        np.savez_compressed(path,mass_kg_m2=self.mass,x_m=np.cumsum(w)-w/2,
            T_K=self.T,Y=self.Y,species=np.array(self.gas.species_names),
            rho_kg_m3=s.density,q_W_m3=s.heat_release_rate,time_s=self.time,P_Pa=self.P)
