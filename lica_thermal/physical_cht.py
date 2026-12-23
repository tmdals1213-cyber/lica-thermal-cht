"""Physical-time native momentum / mass / fixed-solid CHT Picard coupling.

First-order pressure projection: explicit LICA momentum, implicit conservative
enthalpy. This initial bridge is laminar, fixed geometry and periodic in z;
the full moving-IBM rotor is a separate integration, not silently substituted.
"""
import numpy as np
from .physical_momentum import face_density
from .density_law import DensityTable


class PhysicalCHT:
    def __init__(self,model,momentum,projection,energy,p0=101325.,gas_R=287.05,*,density_table=None):
        self.model=model;self.momentum=momentum;self.projection=projection;self.energy=energy;self.p0=p0;self.R=gas_R
        self.density_table=density_table
        if density_table is None:
            self.reference_density=p0/(gas_R*300.)
        else:
            if not isinstance(density_table,DensityTable) or density_table.pressure_Pa!=p0:
                raise ValueError('Density table must match the thermodynamic pressure')
            inlet=next(b['spec'] for b in model.boundaries if b['key']=='xmin')
            if inlet['type']!='advective':
                raise ValueError('Density table requires a prescribed inlet temperature')
            ref=float(density_table(inlet['inflow_K']))
            if not (np.isclose(momentum.rho,ref,rtol=1.e-12,atol=0.) and
                    np.allclose(model.rhocp[model.fluid],ref*energy.cp,rtol=1.e-12,atol=0.)):
                raise ValueError('Inlet, momentum and thermal reference densities must agree')
            self.reference_density=ref
        if energy.periodic!=(False,False,True):raise ValueError('Native bridge requires matching periodic-z energy transport')

    def _fluid_density(self,temperature,mask):
        absolute=np.asarray(temperature).reshape(self.model.shape,order='F')[mask]
        if self.density_table is not None:
            return self.density_table(absolute)
        return self.p0/(self.R*absolute)

    def step(self,temperature,density,velocity,dt,*,feedback=True):
        m=self.model;mask=m.fluid.reshape(m.shape,order='F');h=np.array([np.diff(e)[0] for e in m.edges])
        if dt<=0:raise ValueError('Positive physical time step required')
        max_u=np.array([np.max(abs(f)) for f in velocity]);cfl=float(dt*np.sum(max_u/h))
        visc=float(dt*self.momentum.nu*self.reference_density/np.min(density)*np.sum(1/h**2))
        if cfl>.1 or visc>.2:raise ValueError(f'Explicit physical predictor step too large: CFL={cfl:g}, viscous number={visc:g}')
        # Evaluate momentum from the OLD physical state exactly once per step;
        # thermodynamic iterations do not advance flow time repeatedly.
        provisional=self.momentum.predict(dt,density,velocity);guess=np.asarray(temperature).copy()
        for iteration in range(1,51):
            target=np.full(m.shape,self.reference_density)
            if feedback:target[mask]=self._fluid_density(guess,mask)
            mass,pressure,audit=self.projection.project(m.edges,provisional,dt,density,target,fluid=mask,periodic=(0,0,1))
            candidate,heat=self.energy.step(temperature,density,target,mass,dt)
            change=float(np.max(abs(candidate-guess)))
            if change<1e-9:break
            guess=candidate
        else:raise RuntimeError('Physical temperature-density coupling failed to converge')
        faces=[q/r for q,r in zip(mass,face_density(target,self.reference_density))]
        eos=float(np.max(abs(target[mask]-self._fluid_density(candidate,mask)))) if feedback else None
        volume=m.volume.reshape(m.shape,order='F');net=float(np.sum((target-density)[mask]*volume[mask])/dt)
        net+=float(np.sum(mass[0][-1]-mass[0][0])*h[1]*h[2])
        return candidate,target,faces,pressure,dict(coupling_iterations=iteration,temperature_iteration_change_K=change,
            EOS_density_residual_kg_m3=eos,CFL=cfl,viscous_number=visc,global_mass_residual_kg_s=net,
            inlet_mass_kg_s=float(mass[0][0].sum()*h[1]*h[2]),outlet_mass_kg_s=float(mass[0][-1].sum()*h[1]*h[2]),
            pressure=audit,heat=heat,temperature_to_density_to_momentum_active=feedback,
            density_model=('constant' if not feedback else
                           'ideal_gas' if self.density_table is None else 'isobaric_table'),
            scope='Physical-time original LICA momentum, conservative mass/enthalpy and fixed-solid conduction; first-order laminar with periodic z. No rotating-IBM transient CHT claim.')
