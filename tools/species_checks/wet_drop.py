"""Spherical diffusion-limited front benchmark on a 3D Cartesian mesh.

A single radius parameter constrains the front to a sphere; it is determined
by an integrated interfacial mass balance over reconstructed tetrahedral
patches, not prescribed from the reference radius. An independent Maxwell
radius-squared law checks displacement. Native LICA projects mixture storage
to open faces. This is not a general PLIC advection or vapor-field solver.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.optimize import brentq
from lica_thermal.gyroid_cut import CORNERS, TETS, positive_simplex
from lica_thermal.wet_surface import vapor_fraction
from lica_thermal.phase_change import phase_transfer
from lica_thermal.moving_mass import MovingMassProjection

RL, RG, DIFF, LATENT = 997., 1.18, 2.5e-5, 2.45e6
R0, DT = 250.e-6, .5


class Drop:
    def __init__(self,n):
        edges=np.linspace(-2*R0,2*R0,n+1)
        self.edges=[edges]*3
        self.h=edges[1]-edges[0]
        self.shape=(n,n,n)
        base=np.stack(np.meshgrid(*(3*[edges[:-1]]),indexing='ij'),axis=-1).reshape(-1,3)
        p=base[:,None,:]+self.h*CORNERS
        radii=np.linalg.norm(p,axis=-1)
        self.rmin,self.rmax=radii.min(1),radii.max(1)
        self.p,self.r=p,radii

    def geometry(self,r):
        ix=np.flatnonzero((self.rmin<r)&(self.rmax>=r))
        v=np.where(self.rmax<r,self.h**3,0.)
        area=[]
        points,f=self.p[ix],r-self.r[ix]
        for t in TETS:
            volume,_,pieces=positive_simplex(points[:,t],f[:,t],True)
            v[ix]+=volume
            area.extend(piece[1] for piece in pieces)
        if not area or not np.isfinite(v).all() or v.min()<0 or v.max()>self.h**3*(1.+1e-12):
            raise ValueError('Invalid drop intersection')
        return v.reshape(self.shape),np.concatenate(area)


def check(projection,n,case,out):
    g=Drop(n)
    v0,a0=g.geometry(R0)
    tw={'evaporation':308.15,'condensation':283.15}[case]
    drive=RG*DIFF*(vapor_fraction(303.15,.60)-vapor_fraction(tw,1.))
    def balance(r, details=False):
        v1,_=g.geometry(r)
        mid=.5*(R0+r)
        _,am=g.geometry(mid)
        budget=phase_transfer(drive*am/mid,DT,RL,RG,LATENT)
        if details:
            return v1,budget
        return ((v1-v0).sum()-budget.liquid_m3.sum())/v0.sum()
    r1=brentq(balance,.96*R0,1.04*R0,xtol=1.e-19,rtol=1.e-15)
    v1,budget=balance(r1,True)
    # Independent continuous solution d(R^2)/dt = 2 D rho_g DeltaY / rho_l.
    exact=np.sqrt(R0**2+2*drive*DT/RL)
    def mass(v):
        return (RL-RG)*v + RG*g.h**3
    areas=[np.full(tuple(n+int(d==k) for d in range(3)),g.h**2) for k in range(3)]
    flux,_,audit=projection.project(g.edges,[np.zeros_like(a) for a in areas],DT,
                                   mass(v0),mass(v1),areas,pressure_kind=(1,)*6,
                                   tolerance=1.e-11)
    vent=sum((f.take(-1,axis=d)-f.take(0,axis=d)).sum() for d,f in enumerate(flux))/RG
    displacement_error=abs((r1-R0)/(exact-R0)-1.)
    mass_error=abs(RL*(v1-v0).sum()/budget.liquid_kg.sum()-1.)
    vent_error=abs(vent/budget.expansion_m3.sum()-1.)
    if not (mass_error<1e-9 and vent_error<1e-8 and
            audit['relative_integrated_mass_defect']<1.e-8 and (r1-R0)*(exact-R0)>0):
        raise AssertionError((mass_error,vent_error,audit))
    np.savez_compressed(out/f'{case}_{n}.npz',old_alpha=v0/g.h**3,new_alpha=v1/g.h**3,
                        radius_m=r1,edges_m=g.edges[0])
    return dict(n=n,initial_area_relative_error=float(abs(a0.sum()/(4*np.pi*R0**2)-1)),
                displacement_um=float((r1-R0)*1.e6),analytical_um=float((exact-R0)*1.e6),
                displacement_relative_error=float(displacement_error),
                liquid_mass_relative_error=float(mass_error),expansion_relative_error=float(vent_error),
                pressure_relative_error=audit['relative_integrated_mass_defect'],
                latent_J=float(budget.latent_J.sum()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    proj=MovingMassProjection('build/moving_mass_002')
    summary={}
    for label in ('evaporation','condensation'):
        runs=[check(proj,n,label,args.output) for n in (18,30,42)]
        print(label,[(r['n'],r['displacement_um'],r['displacement_relative_error']) for r in runs],flush=True)
        if not (runs[-1]['displacement_relative_error']<.01 and
                runs[-1]['displacement_relative_error']<runs[0]['displacement_relative_error']):
            raise AssertionError('Sphere response failed grid check')
        summary[label]=runs
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
