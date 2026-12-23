"""Replay only the 3 x 6 x 3 phase-band fixture, with the same single-T dynamics."""
from pathlib import Path
from functools import partial,lru_cache
from types import SimpleNamespace
import numpy as np
from lica_thermal.phase_initial import initial_state
from lica_thermal import vof_phase
from lica_thermal.vof_flow import ClosedTwoPhase
from .phase_band_check import GeometricVOF,PLIC,MovingMassProjection,FLUID
import hashlib
import tempfile
from types import ModuleType
from .phase_band_check import stage

PRIOR=Path('evidence')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _operators():
    # Reconstruct the isolated trial from the versioned, guarded transforms.
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)/'band'
        trial=stage(folder)
        source=(folder/'vof_phase_candidate.py').read_text(encoding='utf8')
    code=compile(source,'<phase_band_candidate>','exec')
    def load(stem):
        if stem!='vof_phase':
            raise ValueError(stem)
        module=ModuleType('lica_thermal._thermal_probe_vof_phase')
        module.__package__='lica_thermal'
        exec(code,module.__dict__)
        return module
    return trial.ClosedTwoPhase,load


@lru_cache(maxsize=8)
def operators(upper):
    if upper is None:
        return ClosedTwoPhase,vof_phase
    cls,load=_operators()
    if upper=='projection_only':
        return cls,vof_phase
    module=load('vof_phase')
    module.band_geometry=partial(module.band_geometry,upper=upper)
    return cls,module


def fixture():
    return SimpleNamespace(k=PLIC('build/plic_002',2),pr=MovingMassProjection('build/moving_mass_002'))


def setup(objects,upper,side,frac,liquid_K,rh,width=.001):
    cls,module=operators(upper)
    g=GeometricVOF(objects.k,(3,6,3),np.array([.001,width,.001]))
    f=cls(g,objects.pr,FLUID,[0.,0.,0.])
    pc=module.VentedPhaseChange(f,module.AirWater(298.15,rh))
    a=np.zeros(g.shape)
    a[:,:3]=1.
    if side=='gas':
        a[:,3,:]=frac
    elif side=='liquid':
        a[:,2,:]=1.-frac
    else:
        raise ValueError(side)
    return pc,a


def run(objects,*,side='gas',frac=.1,upper=.125,width=.001,liquid_K=282.,rh=.8,
        steps=1,duration=.0001,legacy=False):
    pc,a=setup(objects,upper,side,frac,liquid_K,rh,width)
    g,s,fluid=pc.g,pc.prop,pc.fluid
    z=initial_state(pc,a,liquid_K,s.reservoir_K)
    if legacy:
        z.temperature=np.where(a>.5,liquid_K,s.reservoir_K)
    initial=z
    def inventory(v):
        ml=g.vol*fluid.rho_l*v.alpha
        mg=g.vol*fluid.rho_g*(1.-v.alpha)
        mv=mg*v.vapor
        sensible=(ml*s.cp_l+mg*s.cp_g)*(v.temperature-s.reference_K)
        return ml,mv,sensible
    l0,v0,h0=inventory(initial)
    target=(l0*s.cp_l*(liquid_K-s.reference_K)
           +g.vol*fluid.rho_g*(1.-a)*s.cp_g*(s.reservoir_K-s.reference_K))
    area=g.areas[1][:,3,:].sum()
    mixed=(a>0.)&(a<1.)
    dt=duration/steps
    dm=out=heat=area_err=volume=stage_energy=0.
    individual=[]
    for i in range(steps):
        z,p,r=pc.advance(z,dt,step=i)
        dm+=r['transfer_kg']
        out+=r['vapor_out_kg']
        heat+=r['sensible_out_J']
        individual.append(float(r['transfer_kg']/(dt*area)))
        area_err=max(area_err,abs(r['area_m2']/area-1.))
        volume=max(volume,abs(r['volume_source_residual']))
        stage_energy=max(stage_energy,abs(r['energy_defect_J']))
        if (np.any(z.alpha<0.) or np.any(z.alpha>1.) or np.any(z.vapor<0.)
                or np.any(z.vapor>1.) or not np.isfinite([z.temperature,z.vapor,z.alpha]).all()):
            raise AssertionError('Unbounded field')
    l1,v1,h1=inventory(z)
    # Rebuild total water and sensible + vapor latent energy from the
    # endpoints and reservoir exchange. No internal latent or solver
    # energy-defect term enters these two independent balances.
    water=float((l1-l0).sum()+(v1-v0).sum()+out)
    energy=float((h1-h0).sum()+heat+s.latent*((v1-v0).sum()+out))
    return dict(side=side,frac=frac,upper=upper,width_m=width,liquid_K=liquid_K,rh=rh,
            steps=steps,duration_s=duration,legacy=legacy,flux_kg_m2_s=float(dm/(duration*area)),
            initial_mixed_K=float(initial.temperature[mixed].mean()) if mixed.any() else None,
            initial_sensible_error_J=float((h0-target).sum()),
            max_initial_cell_error_J=float(abs(h0-target).max()),
            water_kg=water,energy_J=energy,liquid_defect_kg=float((l1-l0).sum()-dm),
            area_relative=float(area_err),volume_source_residual=volume,
            solver_energy_defect_J=stage_energy,individual_flux_kg_m2_s=individual)
