"""Small analytical fixtures verify coupling, rejection gates and field reuse.

These are synthetic algebra fixtures, never accepted as CFD performance data.
"""
from pathlib import Path
import copy
import json
import math
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from lica_thermal.cpu_system_analysis import connect, export_fields, read_accepted, transform_field


def main():
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)
    def rejects(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    def stream(m, inlet, outlet, q):
        return dict(inlet_kg_s=m, outlet_kg_s=m, prescribed_port_net_kg_s=m,
                    total_boundary_reverse_inflow_kg_s=0., inlet_K=inlet, outlet_K=outlet, heat_gained_W=q)
    def flow(name):
        return dict(name=name, steady_converged=True, relative_local_mass_defect=0.,
                    relative_prescribed_flow_defect=0., max_wall_interpolation_residual_m_s=0.)
    common = dict(passed=True, state='complete', relative_heat_balance=0.,
                  relative_interface_balance=0., scaled_thermal_residual=0.,
                  geometry={'design': {'fixture_only': True}})
    cp = dict(common, component='cold_plate', heater_power_W=50., heater_to_inlet_resistance_K_W=.2,
              heater_region_peak_K=313.15, temperature_max_K=313.15, flows=[flow('water')],
              streams={'water': stream(.0025, 303.15, 303.15 + 50 / (.0025 * 4180), 50.)},
              pressure={'water': {'total_pressure_drop_Pa': 100.}})
    hx = dict(common, component='exchanger', heat_transfer_W=1200., effectiveness=20 / 41.8,
              flows=[flow('hot'), flow('cold')],
              streams={'hot': stream(.01, 363.15, 363.15 - 1200 / 41.8, -1200.),
                       'cold': stream(.01, 303.15, 303.15 + 1200 / 41.8, 1200.)},
              pressure={'hot': {'total_pressure_drop_Pa': 200.}, 'cold': {'total_pressure_drop_Pa': 150.}})
    setup = dict(total_heat_W=200., facility_inlet_K=303.15, heater_footprint_limit_K=358.15,
                 temperature_support_K=[303.15, 363.15], water={'rho_kg_m3': 995.7, 'cp_J_kgK': 4180.})
    case = dict(name='synthetic_only', plates=4, cp='CP', hx='HX',
                plate_flow_L_min=.0025 / 995.7 * 60000, it_flow_L_min=.01 / 995.7 * 60000)
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        folders = [base / 'cp', base / 'hx']
        for folder, d in zip(folders, [cp, hx]):
            folder.mkdir()
            (folder / 'result.json').write_text(json.dumps(d))
            np.savez_compressed(folder / 'geometry.npz', fixture_only=np.array([True]))
        cpfile, hxfile = [f / 'result.json' for f in folders]
        r = connect(cpfile, hxfile, case, setup)
        t = r['loop']['temperature']
        check('energy_in_both_loops', abs(41.8 * (t['hx_hot_inlet_K'] - t['hx_hot_outlet_K']) - 200) < 1e-9 and
              abs(41.8 * (t['facility_outlet_K'] - t['facility_inlet_K']) - 200) < 1e-9)
        check('mixed_branch_outlet_returns_to_HX', abs(t['cold_plate_inlet_K'] + 50 / 10.45 - t['hx_hot_inlet_K']) < 1e-10)
        check('parallel_pressure_is_one_branch', r['hydraulics']['IT_Pa'] == 300.)
        check('pump_work_both_circuits', abs(r['hydraulics']['ideal_fluid_power_W'] - .01 * 450 / 995.7) < 1e-14)
        check('temperature_limit_is_reached', abs(r['load_capacity']['footprint_at_limit_K'] - 358.15) < 1e-10)
        check('fixed_input_equals_heat_rejected', r['loop']['heat_rejected_W'] == 200.)
        check('no_chip_junction_claim', r['loop']['cpu_peak_temperature_K'] is None)
        check('wrong_branch_flow_rejected', rejects(lambda: connect(cpfile, hxfile, dict(case, plates=2), setup)))
        check('unsupported_total_load_flagged', connect(cpfile, hxfile, case, dict(setup, total_heat_W=10000.))['state'] == 'requested_load_outside_support')
        zero = connect(cpfile, hxfile, case, dict(setup, total_heat_W=0.))
        check('zero_load_equilibrium', zero['heater_footprint_peak_K'] == 303.15 and all(v == 303.15 for v in zero['loop']['temperature'].values()))
        for name, change in [('smoke', {'passed': False, 'state': 'smoke_only_not_steady'}),
                             ('nonfinite_balance', {'relative_heat_balance': float('nan')}),
                             ('unconverged', {'flows': [dict(flow('water'), steady_converged=False)]})]:
            cpfile.write_text(json.dumps(dict(cp, **change)))
            check('reject_' + name, rejects(lambda: connect(cpfile, hxfile, case, setup)))
        bad = copy.deepcopy(cp)
        bad['streams']['water']['total_boundary_reverse_inflow_kg_s'] = .001
        cpfile.write_text(json.dumps(bad))
        check('reject_backflow', rejects(lambda: connect(cpfile, hxfile, case, setup)))
        bad = copy.deepcopy(cp)
        bad['pressure']['water']['total_pressure_drop_Pa'] = -1.
        cpfile.write_text(json.dumps(bad))
        check('reject_negative_pressure_for_pumping', connect(cpfile, hxfile, case, setup)['hydraulics']['state'].startswith('rejected'))
        cpfile.write_text(json.dumps(cp))
        arrays = [np.array([303.15, 313.15, 303.15, 307., np.nan, np.nan]).reshape(3, 1, 1, 2),
                  np.array([320., 330., 363.15, 340., 303.15, 320.]).reshape(3, 1, 1, 2)]
        for folder, arr in zip(folders, arrays):
            np.savez_compressed(folder / 'temperature.npz', temperature_K=arr, temperature_defined=np.isfinite(arr))
        exported = export_fields(r, *folders, base / 'fields')
        with np.load(base / 'fields/cold_plate_temperature.npz') as z:
            check('phase_masks_preserved', np.array_equal(np.isfinite(arrays[0]), z['temperature_defined']))
            check('field_max_matches_system', abs(np.nanmax(z['temperature_K']) - r['maximum_component_temperature_K']) < 1e-10)
        check('field_source_provenance', len(exported['exchanger']['source_temperature_sha256']) == 64)
        # The silicon maximum can exceed every temperature in the plate file.
        # Package coordinates must not receive a temperature shift/scale.
        layered=copy.deepcopy(cp);layered.update(heater_region='silicon_volume',heater_region_peak_K=318.15,
            temperature_max_K=318.15,heater_to_inlet_resistance_K_W=.3,
            layers=[dict(name='silicon',minimum_K=314.,maximum_K=318.15,volume_mean_K=316.)],
            solid_interfaces=[dict(name='silicon_spreader',heat_W=50.,mean_face_K=315.)],
            thermal_resistance_segments=[dict(segment='combined_fixture',K_W=.3,delta_T_K=15.)],package_scope='Synthetic fixture only')
        cpfile.write_text(json.dumps(layered));rr=connect(cpfile,hxfile,case,setup)
        coords=np.array([.0105,.0115]);np.savez_compressed(folders[0]/'stack_temperature.npz',silicon_K=np.array([314.,318.15]),silicon_coordinate_0_m=coords)
        ee=export_fields(rr,*folders,base/'stack_fields')
        with np.load(base/'stack_fields/stack_temperature.npz') as z:
            check('stack_peak_matches_all_material_system_max',abs(z['silicon_K'].max()-rr['maximum_component_temperature_K'])<1e-10)
            check('stack_coordinates_preserved',np.array_equal(coords,z['silicon_coordinate_0_m']))
        check('layer_temperature_transform_matches_export',abs(rr['solid_layers'][0]['maximum_K']-ee['solid_stack']['temperature_max_K'])<1e-10)
        check('stack_source_hash_recorded',len(ee['solid_stack']['source_temperature_sha256'])==64)
        check('package_not_reported_omitted',not any('No package/TIM' in v for v in rr['assumptions']))
        check('zero_field_remains_defined_only_in_existing_phases',
              np.nanmax(transform_field(arrays[0], zero['field_transforms']['cold_plate'])) == 303.15)
        # Reproduce both rejection paths without archived CFD run directories.
        for kind, good in (("cold_plate", cpfile), ("exchanger", hxfile)):
            sample = json.loads(good.read_text())
            sample.update(component=kind, state="smoke_only_not_steady", passed=False)
            bad = base / (kind + "_smoke.json")
            bad.write_text(json.dumps(sample))
            check("reject_smoke_" + kind, rejects(lambda: read_accepted(bad, kind)))
    out = ROOT / 'verification/cpu_system_analysis_001.json'
    out.write_text(json.dumps({'passed': True, 'checks': checks, 'count': len(checks),
        'scope': 'Analytical software checks, not new accepted CFD or a system performance prediction'}, indent=2))
    print(json.dumps({'passed': True, 'checks': len(checks), 'report': str(out)}))


if __name__ == '__main__':
    main()
