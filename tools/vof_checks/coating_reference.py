"""Axial diffusion in a closed, circular cut-cell tube and solvent equilibrium.

The tube is full of stationary liquid. A cosine with zero normal derivative
at both ends has a known decay rate. The reference is a cell average, so
cell-centre sampling error does not masquerade as discretization error.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from lica_thermal.coating import SolutionLaw, transport_solute
from lica_thermal.vof_wetting import embedded_grid
from .test_solvent_activity import exchange, duct, PLIC, MovingMassProjection, ClosedTwoPhase, FLUID


def diffusion(kernel, n, steps):
    length = .01
    diameter = .00774
    diffusivity = 1.e-9
    rho = 1000.
    fourier = .04
    duration = fourier * length**2 / diffusivity
    # Vary only axial resolution. The cross section and its cuts stay fixed.
    transverse = 6
    dx = length / transverse
    i, _, k = np.indices((transverse + 1, n + 1, transverse + 1))
    level = (diameter/2)**2 - ((i-3)*dx)**2 - ((k-3)*dx)**2
    g = embedded_grid(kernel, level, [dx, length/n, dx])
    if not g.partial.any():
        raise RuntimeError("Expected cut cells")
    alpha = g.active.astype(float)
    carrier = g.vol * rho
    law = SolutionLaw(diffusivity, 0., .8)
    flux = [np.zeros_like(A) for A in g.areas]
    dt = duration / steps
    mean = .2
    mode = .1 * np.sinc(.5/n) * np.cos(np.pi*(np.arange(n)+.5)/n)[None, :, None]
    inventory = carrier*(mean+mode)
    initial = inventory.sum()
    max_defect = 0.
    for _ in range(steps):
        inventory, w, log = transport_solute(g, rho, alpha, alpha, inventory, flux, dt, law)
        max_defect = max(max_defect, log['solute_cell_defect_kg'])
    def fluctuation_error(eigenvalue):
        exact = mode * np.exp(-fourier * eigenvalue)
        return float(np.sqrt(np.sum(carrier*(w-mean-exact)**2)/np.sum(carrier*exact**2)))
    continuous = fluctuation_error(np.pi**2)
    spatial_operator = fluctuation_error((2*n*np.sin(np.pi/(2*n)))**2)
    relative_mass_error = float(abs(inventory.sum()/initial-1.))
    if relative_mass_error > 1.e-10 or np.any(inventory[~g.active]):
        raise ArithmeticError("Nonvolatile mass lost or stored outside the tube")
    return dict(axial_cells=n, cut_cells=int(g.partial.sum()), steps=steps, dt_s=dt,
                continuous_L2=continuous, semidiscrete_L2=spatial_operator,
                relative_mass_error=relative_mass_error, worst_cell_defect_kg=max_defect)


def reference():
    kernel = PLIC('build/plic_002', 2)
    projection = MovingMassProjection('build/moving_mass_002')
    joint = [diffusion(kernel, n, n*n//16) for n in (8, 16, 32)]
    time = [diffusion(kernel, 16, steps) for steps in (4, 8)] + [joint[1]]
    def orders(rows, key):
        return [float(np.log2(a[key]/b[key])) for a, b in zip(rows, rows[1:])]
    joint_order = orders(joint, 'continuous_L2')
    time_order = orders(time, 'semidiscrete_L2')
    if not (min(joint_order) > 1.8 and min(time_order) > .85):
        raise ArithmeticError("Unexpected refinement behavior")
    flow = ClosedTwoPhase(duct(kernel, 8), projection, FLUID, [0, 0, 0])
    transfer = []
    for fill, stencil in [(3., 'shared_face'), (3.35, 'mixed_PLIC')]:
        for rh, expected_sign in [(.85, -1), (.9, 0), (.95, 1)]:
            _, r, audit = exchange(flow, fill, rh, 3.)
            m = r['transfer_kg']
            if ((expected_sign and expected_sign*m <= 1.e-15)
                    or (not expected_sign and abs(m) >= 1.e-21)):
                raise ArithmeticError("Expected zero flux at 90% relative humidity")
            transfer.append(dict(stencil=stencil, relative_humidity=rh,
                to_liquid_kg=m, peak_vapor_balance_kg=float(np.max(abs(audit['vapor_kg'])))))
    files = ['lica_thermal/coating.py', 'lica_thermal/vof_phase.py',
             'lica_thermal/phase_balance.py', 'tools/vof_checks/test_solvent_activity.py',
             'tools/vof_checks/coating_reference.py']
    return dict(scope='Component verification only. No real coating recipe or equipment.',
                tube=dict(length_m=.01, diameter_m=.00774, duration_s=4000., diffusivity_m2_s=1.e-9,
                          joint=joint, joint_order=joint_order, time=time, time_order=time_order),
                ideal_solution=dict(solute_fraction=.25, molar_mass_ratio=3., initial_K=298.15,
                                    dt_s=.0002, equilibrium_RH=.9, cases=transfer),
                source_sha256={k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files})


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    data = json.dumps(reference(), allow_nan=False, indent=2)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open('x', encoding='utf8', newline='\n') as f:
            f.write(data + '\n')
    else:
        print(data)
