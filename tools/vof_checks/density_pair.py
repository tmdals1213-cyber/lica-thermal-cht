"""Paired 16 x 8 x 4 regression of the native fixed-solid CHT operators."""
from pathlib import Path
import tempfile
import numpy as np

from tools.verify_physical_cht import (case, build, PhysicalMomentum, TransientMassProjection,
                                      TransientCHTEnergy, PhysicalCHT)
from lica_thermal.density_law import DensityTable


def table_pair():
    # Manufactured inputs for a coupling test only. No water property data.
    spec=case()
    spec['materials']['air'].update(rho_kg_m3=1000.,cp_J_kgK=4180.,k_W_mK=.6)
    spec['materials']['synthetic']=spec['materials'].pop('air')
    spec['background'].update(name='synthetic',material='synthetic')
    m=build(spec)
    mask=m.fluid.reshape(m.shape,order='F')
    rho=np.full(m.shape,1000.)
    inlet=np.full(m.shape[1],.02)
    inlet[:2]=0.
    dt=.0001
    table=DensityTable([295,300,305,315],[1002,1000,998,992],101325.)
    with tempfile.TemporaryDirectory() as folder:
        native=PhysicalMomentum(Path('build/physical_momentum_001'),Path(folder),m,1.e-6,1000.,inlet)
        projection=TransientMassProjection(Path('build/transient_mass_001'))
        energy=TransientCHTEnergy(m,4180.,periodic=(False,False,True))
        engine=PhysicalCHT(m,native,projection,energy,density_table=table)
        initial=[]
        for axis in range(3):
            shape=list(m.shape)
            shape[axis]+=1
            initial.append(np.zeros(shape))
        initial[0][:]=inlet[None,:,None]
        initial_mass,_,_=projection.project(m.edges,[f*1000. for f in initial],dt,rho,rho,
                                             fluid=mask,periodic=(0,0,1))
        def run(switch,heated):
            u=[f/1000. for f in initial_mass]
            t=m.initial.copy() if heated else np.full(m.n,300.)
            r=rho.copy()
            steps=[]
            for i in range(30):
                t,r,u,p,a=engine.step(t,r,u,dt,feedback=switch)
                tf=t.reshape(m.shape,order='F')[mask]
                expected=1000.-.4*(tf-300.) if switch else 1000.
                if tf.min()<295. or tf.max()>305.:
                    raise AssertionError('Analytic check only in the first two linear intervals')
                steps.append(dict(step=i+1,law=a['density_model'],T_fluid_K=float(tf.max()),
                    min_rho_kg_m3=float(r[mask].min()),max_rho_kg_m3=float(r[mask].max()),
                    eos_kg_m3=float(np.max(abs(r[mask]-expected))),iters=a['coupling_iterations'],
                    mass_kg_s=a['global_mass_residual_kg_s'],heat_J=a['heat']['energy_defect_J']))
            return steps,t,r,u,p
        flat=run(True,False)
        heated=run(True,True)
        control=run(False,True)
        fixed=control[2]
        if not np.array_equal(fixed,rho) or not np.array_equal(heated[2][~mask],rho[~mask]):
            raise AssertionError('Unexpected change outside the fluid EOS')
        rows=heated[0]+control[0]+flat[0]
        return dict(table_K=table.temperature_K,table_kg_m3=table.density_kg_m3,pressure_Pa=table.pressure_Pa,
                    dt_s=dt,steps=30,isothermal=flat[0],heated=heated[0],feedback_off=control[0],
                    isothermal_defect_K=float(np.max(abs(flat[1]-300.))),
                    density_drop_kg_m3=float(np.max(fixed[mask]-heated[2][mask])),
                    max_velocity_change_m_s=max(float(np.max(abs(x-y))) for x,y in zip(heated[3],control[3])),
                    max_pressure_change_Pa=float(np.max(abs(heated[4]-control[4]))),
                    max_eos_error_kg_m3=max(abs(x['eos_kg_m3']) for x in rows),
                    max_heat_defect_J=max(abs(x['heat_J']) for x in rows),
                    max_mass_defect_kg_s=max(abs(x['mass_kg_s']) for x in rows))


if __name__=='__main__':
    print({k:v for k,v in table_pair().items() if not isinstance(v,list)})
