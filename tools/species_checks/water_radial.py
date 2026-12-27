"""Independent radial conduction and developed constant-flux tube comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np

from lica_thermal.gyroid_exchanger import WATER, STEEL, MU
from lica_thermal.water_bore import DevelopedBore
from lica_thermal.water_radial import BoreSection
from .water_bore import Bores, SHIFTS, RADIUS
from .water_duct import source_hashes

MASS = 4.e-5
TW = 323.15
DT = 10.
NUSSELT = 48./11.
COUNTS = (8.37, 16.37, 32.37)


def compare(n, shift, *, developed=False, solid_k=STEEL['k_W_mK'], diagnostic=False):
    g = Bores(n, shift)
    k, cp, rho = (WATER[name] for name in ('k_W_mK', 'cp_J_kgK', 'rho_kg_m3'))
    R = g.radius
    source = 4.*k*DT/R**2
    q0 = source*R/2.
    result = dict(diameter_cells=n, shift_cells=list(shift), h_m=g.h, solid_k_W_mK=solid_k,
                  min_volume_fraction=float(g.volume[g.volume > 0.].min()/g.h**3),
                  q_reference_W_m2=q0, water_mass_kg_s=0.)
    load = source*g.volume[1, 0]
    if developed:
        # Steady axial enthalpy decrease integrated over a slice of length h.
        _, flux, _, momentum = DevelopedBore(g, 1, MASS).solve(MU)
        grad = -source*np.pi*R**2/(cp*MASS)
        load = -rho*cp*grad*g.h*flux[0][0]
        result.update(water_mass_kg_s=MASS, bulk_gradient_K_m=float(grad),
                      momentum_defects=momentum['defects'])
    mask = g.volume[1, 0] > 0.
    r2 = np.sum(((g.phase_centroids[1, 0][mask, 1:]-g.origin)/R)**2, axis=1)
    liquid = TW+DT*(1.5-2.*r2+.5*r2**2 if developed else 1.-r2)

    def steel(x):
        return TW-DT*k/solid_k*np.log(np.sum(((x-g.origin)/R)**2, axis=1))

    jacket = g.volume[0, 0] > 0.
    metal = steel(g.phase_centroids[0, 0][jacket, 1:])
    for name in (['baseline', 'quadratic', 'rejected'] if diagnostic else ['baseline', 'quadratic']):
        op = BoreSection(g, solid_k=solid_k, quadratic=name == 'quadratic')
        if name == 'rejected':
            op._correct(half_cell=False)
        T, wall, q, state = op.solve(load, steel(op.exterior_yz))
        area = op.area

        def rms(a, weight):
            return float(np.sqrt(np.average(a*a, weights=weight)))

        errors = dict(water_rms_over_DT=rms((T[1, 0][mask]-liquid)/DT, g.volume[1, 0][mask]),
                      metal_rms_K=rms(T[0, 0][jacket]-metal, g.volume[0, 0][jacket]),
                      wall_rms_K=rms(wall-TW, area),
                      flux_rms=rms(q/q0-1., area), flux_max=float(abs(q/q0-1.).max()),
                      flux_mean=float(np.average(q, weights=area)/q0-1.))
        if developed:
            bulk = np.average(T[1, 0][mask], weights=flux[0][0][mask])
            dT = bulk-np.average(wall, weights=area)
            nu = 2.*R*np.average(q, weights=area)/(k*dT)
            state.update(Nu=float(nu), bulk_minus_wall_K=float(dT))
            errors.update(Nu=float(nu/NUSSELT-1.))
        state.update(errors=errors, min_wall_flux_W_m2=float(q.min()),
                     reverse_patches=int((q < 0.).sum()))
        if name != 'rejected' and not np.all(q > 0.):
            raise RuntimeError('Reversed wall flux on heated circular reference')
        result[name] = state
    return result


def affine():
    """Oblique constant gradient across a curved interface of equal conductivity."""
    g = Bores(16.37, SHIFTS[1])
    k = WATER['k_W_mK']
    gradient = np.array([-780., 980.])
    answer = dict(gradient_K_m=gradient.tolist(), solid_k_W_mK=k, water_mass_kg_s=0.)
    for name in ('baseline', 'quadratic'):
        op = BoreSection(g, solid_k=k, quadratic=name == 'quadratic')
        T, t, q, energy = op.solve(np.zeros(g.shape[1:]), TW+op.exterior_yz @ gradient)
        exact = TW+op.centre @ gradient
        thermal = TW+g.patches['point'][:, 1:] @ gradient
        exact_flux = k*(g.patches['normal'][:, 1:] @ gradient)
        answer[name] = dict(max_T_K=float(abs(T.ravel()[op.ids]-exact).max()),
                            max_wall_K=float(abs(t-thermal).max()),
                            max_flux_W_m2=float(abs(q-exact_flux).max()), energy=energy)
    return answer


def report():
    sources = ['lica_thermal/'+f for f in
               ('water_200kPa.json', 'water_cht.py', 'gyroid_cut_cht.py', 'gyroid_exchanger.py',
                'component_geometry.py', 'gyroid_cut.py', 'thermal_linear.py', 'water_bore.py',
                'water_radial.py')]
    sources.extend(['tools/species_checks/'+f for f in
                    ('water_duct.py', 'water_bore.py', 'water_radial.py', 'test_water_radial.py')])
    return dict(scope='Single layer, circular interface, constant properties, transverse balance',
                radius_m=RADIUS, wall_reference_K=TW, temperature_scale_K=DT,
                density_kg_m3=WATER['rho_kg_m3'], k_W_mK=WATER['k_W_mK'], mu_Pa_s=MU,
                cp_J_kgK=WATER['cp_J_kgK'], reference_Nu=NUSSELT,
                affine=affine(),
                conduction=[compare(n, s) for n in COUNTS for s in SHIFTS],
                developed=[compare(n, s, developed=True) for n in COUNTS for s in SHIFTS],
                high_contrast=[compare(n, s, solid_k=390., diagnostic=True)
                               for n in COUNTS for s in SHIFTS],
                near_vertex=[compare(n, SHIFTS[0]) for n in (8., 8.000001)],
                source_sha256=source_hashes(sources))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = report()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x', encoding='utf8', newline='\n') as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write('\n')
