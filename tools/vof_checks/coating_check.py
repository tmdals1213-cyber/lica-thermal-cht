"""Run the small solution-transport fixtures after building the core suite."""
import argparse
import hashlib
import json
from pathlib import Path
from lica_thermal.coating import dry_equivalent_m
from lica_thermal.phase_interval import advance_interval
from .test_coating import (
    spinning, PLIC, MovingMassProjection, SolutionLaw, duct, ClosedTwoPhase,
    FLUID, SolutionPhaseChange, AirWater, state)


def run():
    kernel = PLIC('build/plic_002', 2)
    projection = MovingMassProjection('build/moving_mass_002')
    law = SolutionLaw(1.e-9, 4., .60, .1)
    cases = {}
    for label, temp, rh in [('evaporation', 298.15, .4), ('condensation', 282., .8),
                            ('saturated', 298.15, 1.)]:
        g = duct(kernel, 8)
        f = ClosedTwoPhase(g, projection, FLUID, [0, 0, 0])
        pc = SolutionPhaseChange(f, AirWater(298.15, rh), law)
        init = state(f, pc, 3.35, temp)
        _, _, log = pc.advance(init, 2.e-4, step=0)
        cases[label] = {key: log[key] for key in (
            'transfer_kg', 'solute_defect_kg', 'solvent_defect_kg',
            'peak_viscosity_multiplier', 'min_viscosity_multiplier', 'energy_defect_J')}
    if not (cases['condensation']['transfer_kg'] > 0 > cases['evaporation']['transfer_kg']
            and cases['saturated']['transfer_kg'] == 0.):
        raise RuntimeError("Phase transfer sign failed")

    rows = {}
    for label, beta, ref in [('passive', 0., .1), ('matched', 4., .1), ('contrast', 4., 0.)]:
        pc, s = spinning(kernel, projection, SolutionLaw(1.e-9, beta, .6, ref))
        sample = []
        z, _, log = advance_interval(pc, s, 1.5e-4, step=0, ceiling_s=5.e-5,
                                     observe=lambda a, b, i, row: sample.append(row))
        dry = dry_equivalent_m(z.solute_kg, pc.g.dx, 1200.)
        m0 = s.solute_kg.sum()
        rows[label] = dict(
            steps=log['accepted_steps'], final_torque_Nm=sample[-1]['rotor_torque_Nm'],
            peak_mu_ratio=sample[-1]['peak_viscosity_multiplier'],
            total_evaporated_kg=-log['transfer_kg'],
            relative_solute_error=abs(float(z.solute_kg.sum() / m0) - 1.),
            dry_inventory_error=abs(float(dry.sum()*pc.g.dx[0]*pc.g.dx[2]*1200/m0) - 1.),
            max_solute_cell_defect_kg=max(r['solute_cell_defect_kg'] for r in sample),
            water_error_kg=log['water_kg'], energy_error_J=log['energy_J'])
        if max(rows[label]['relative_solute_error'], rows[label]['dry_inventory_error']) > 1.e-11:
            raise RuntimeError("Inventory closure failed")
    if rows['contrast']['final_torque_Nm'] <= rows['passive']['final_torque_Nm']:
        raise RuntimeError("Viscosity contrast missing")
    files = ['lica_thermal/coating.py', 'tools/vof_checks/test_coating.py',
             'tools/vof_checks/coating_check.py']
    return dict(scope='Synthetic component checks only. Contrast changes initial viscosity.',
                rotating_duration_s=1.5e-4, duct_duration_s=2.e-4, duct=cases, rotating=rows,
                sha256={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = json.dumps(run(), indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf8', newline='\n') as target:
            target.write(data + '\n')
    else:
        print(data)
