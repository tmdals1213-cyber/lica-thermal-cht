"""Accepted fixed-flow CFD -> mixed-port cooling loop and reusable 3D fields.

No momentum solve, empirical h, flow interpolation, or pump operating point.
Affine temperature reuse is exact for the frozen constant-property component
energy equations. Uniform mixed interfaces remain a system approximation.
"""
import hashlib
import json
import math
from pathlib import Path

from .cooling_loop import FrozenHXPoint, solve_fixed_flow, positive


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_accepted(path, component):
    path = Path(path)
    d = json.loads(path.read_text())
    if d.get('passed') is not True or d.get('state') != 'complete' or d.get('component') != component:
        raise ValueError('Missing accepted steady ' + component + ' CFD')
    for key, limit in [('relative_heat_balance', 1e-7), ('relative_interface_balance', 1e-7),
                       ('scaled_thermal_residual', 1e-8)]:
        value = d.get(key, float('inf'))
        if not math.isfinite(value) or not 0 <= value <= limit:
            raise ValueError('Component failed ' + key)
    names = ['water'] if component == 'cold_plate' else ['hot', 'cold']
    flows = {f['name']: f for f in d.get('flows', [])}
    for name in names:
        f = flows.get(name, {})
        if f.get('steady_converged') is not True:
            raise ValueError('Unconverged component flow')
        for key, limit in [('relative_local_mass_defect', 1e-8),
                           ('relative_prescribed_flow_defect', 1e-8),
                           ('max_wall_interpolation_residual_m_s', 1e-10)]:
            v = f.get(key, float('inf'))
            if not math.isfinite(v) or not 0 <= v <= limit:
                raise ValueError('Component failed ' + key)
        s = d['streams'][name]
        m = positive(s['prescribed_port_net_kg_s'], 'mass flow')
        mixed=False
        if s.get('port_model'):
            from .mixed_outlet import verify
            mixed=verify(s,4180.)
        if not mixed and max(0., s.get('total_boundary_reverse_inflow_kg_s', 0.)) / m > 1e-4:
            raise ValueError('Backflow requires a richer port interface')
        positive(s['inlet_kg_s'], 'gross inlet flow')
        if abs(s['outlet_kg_s'] / s['inlet_kg_s'] - 1) > 1e-8:
            raise ValueError('Port mass imbalance')
    return d


def connect(cp_path, hx_path, case, setup):
    cp = read_accepted(cp_path, 'cold_plate')
    hx = read_accepted(hx_path, 'exchanger')
    water = setup['water']
    point = FrozenHXPoint.from_gyroid(hx_path, water['cp_J_kgK'])
    n = case['plates']
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError('Positive integer number of plates required')
    mass = cp['streams']['water']['prescribed_port_net_kg_s']
    for current, expected in [(n * mass, point.hot_mass_kg_s),
                              (mass, case['plate_flow_L_min'] / 60000 * water['rho_kg_m3']),
                              (point.hot_mass_kg_s, case['it_flow_L_min'] / 60000 * water['rho_kg_m3'])]:
        if not math.isclose(current, expected, rel_tol=1e-8, abs_tol=1e-15):
            raise ValueError('Requested branch flow differs from CFD; no extrapolation')
    pref = positive(cp['heater_power_W'], 'reference heat')
    tref = cp['streams']['water']['inlet_K']
    r = positive(cp['heater_to_inlet_resistance_K_W'], 'footprint resistance')
    if abs((cp['heater_region_peak_K'] - tref) / pref - r) > 1e-10:
        raise ValueError('Reference footprint response disagrees with saved peak')
    rmax = positive((cp['temperature_max_K'] - tref) / pref, 'maximum temperature response')
    if rmax < r - 1e-10:
        raise ValueError('Reference maximum is below the footprint peak')
    facility = setup['facility_inlet_K']
    lo = max(point.temperature_range_K[0], setup['temperature_support_K'][0])
    hi = min(point.temperature_range_K[1], setup['temperature_support_K'][1])
    if not lo <= facility < hi:
        raise ValueError('Facility temperature lies outside component support')
    g = point.heat_transfer_conductance_W_K
    capacity = point.hot_mass_kg_s * point.cp_J_kgK
    supply_per_W = max(0., 1 / g - 1 / capacity)
    limits = {
        'heater_footprint_limit_W': positive(setup['heater_footprint_limit_K'] - facility, 'temperature margin') / (supply_per_W + r / n),
        'hx_temperature_support_W': (hi - facility) * g,
        'cold_plate_temperature_support_W': (hi - facility) / (supply_per_W + rmax / n),
    }
    allowed = min(limits.values())
    # Validate the derived limit through the same independent port closure.
    capacity_loop = solve_fixed_flow(point, cpu_heat_W=allowed, facility_inlet_K=facility,
                                    it_mass_kg_s=point.hot_mass_kg_s, facility_mass_kg_s=point.cold_mass_kg_s)
    cp_limit_peak = capacity_loop['temperature']['cold_plate_inlet_K'] + allowed * r / n
    if cp_limit_peak > setup['heater_footprint_limit_K'] + 1e-8:
        raise ValueError('Heat capacity violates the footprint temperature target')
    report = dict(case, state='ready', sources={'cold_plate_result_sha256': digest(cp_path),
                  'exchanger_result_sha256': digest(hx_path)},
                  load_capacity={'supported_heat_W': allowed, 'limits': limits,
                                 'limiting_constraint': min(limits, key=limits.get),
                                 'footprint_at_limit_K': cp_limit_peak,
                                 'scope': 'Constant-property fixed-flow model; assumed footprint limit, not a qualified device rating'},
                  assumptions=['Equal parallel branch flows; ideal bulk mixing between components',
                               ('Explicit generic silicon/spreader/TIM with ideal contacts; no real manifold, piping losses, pump curve or temperature-dependent water properties' if cp.get('layers') else
                                'No package/TIM, real manifold, piping losses, pump curve or temperature-dependent water properties'),
                               'Fixed total load comparisons do not have different total rejected heat'])
    if any(s.get('port_model')=='mixed_outlet_reentry_v1' for d in (cp,hx) for s in d['streams'].values()):
        report['assumptions'].append('Local outlet backflow re-enters at the same port mixed exit temperature. Net flow transports heat between components.')
    losses = {'cold_plate_branch': cp['pressure']['water']['total_pressure_drop_Pa'],
              'hx_IT': hx['pressure']['hot']['total_pressure_drop_Pa'],
              'hx_facility': hx['pressure']['cold']['total_pressure_drop_Pa']}
    if all(math.isfinite(v) and v > 0 for v in losses.values()):
        it_dp = losses['cold_plate_branch'] + losses['hx_IT']
        report['hydraulics'] = dict(state='internal_component_stations_only', losses_Pa=losses,
            IT_Pa=it_dp, facility_Pa=losses['hx_facility'],
            ideal_fluid_power_W=(point.hot_mass_kg_s * it_dp + point.cold_mass_kg_s * losses['hx_facility']) / water['rho_kg_m3'],
            scope='Stations 1 mm inside body ends; end segments, pipes, manifold, pump efficiency excluded; pressure needs mesh refinement')
    else:
        report['hydraulics'] = dict(state='rejected_nonpositive_or_nonfinite_loss', losses_Pa={k: v if math.isfinite(v) else None for k, v in losses.items()})
    q = positive(setup['total_heat_W'], 'total heat', zero=True)
    report['total_heat_W'] = q
    try:
        loop = solve_fixed_flow(point, cpu_heat_W=q, facility_inlet_K=facility,
                                it_mass_kg_s=point.hot_mass_kg_s, facility_mass_kg_s=point.cold_mass_kg_s)
        inlet = loop['temperature']['cold_plate_inlet_K']
        peak = inlet + q * r / n
        maximum = inlet + q * rmax / n
        if maximum > hi + 1e-8:
            raise ValueError('Cold-plate maximum exceeds declared temperature support')
        report.update(state='coupled', loop=loop, heater_footprint_peak_K=peak,
                      heat_source_region=cp.get('heater_region','cold_plate_heated_footprint'),
                      maximum_component_temperature_K=maximum,
                      footprint_target_met=peak <= setup['heater_footprint_limit_K'],
                      field_transforms={
                          'cold_plate': {'scale': q / (n * pref), 'reference_K': tref, 'offset_K': inlet},
                          'exchanger': {'scale': (loop['temperature']['hx_hot_inlet_K'] - facility) / (hx['streams']['hot']['inlet_K'] - hx['streams']['cold']['inlet_K']),
                                        'reference_K': hx['streams']['cold']['inlet_K'], 'offset_K': facility}})
        if cp.get('layers'):
            factor=q/(n*pref)
            report['solid_layers']=[dict(layer,**{key:inlet+factor*(layer[key]-tref)
                for key in ('minimum_K','maximum_K','volume_mean_K')}) for layer in cp['layers']]
            report['solid_interfaces']=[dict(v,heat_W=q/n,mean_face_K=inlet+factor*(v['mean_face_K']-tref)) for v in cp['solid_interfaces']]
            report['thermal_resistance_per_plate']=[dict(v,delta_T_K=v['K_W']*q/n) for v in cp['thermal_resistance_segments']]
            report['package_scope']=cp['package_scope']
    except ValueError as exc:
        report.update(state='requested_load_outside_support', reason=str(exc))
    return report


def transform_field(temperature, transform):
    """Preserve phase order and undefined cells; do not blend solid/fluid data."""
    import numpy as np
    if not math.isfinite(transform['scale']) or transform['scale'] < 0:
        raise ValueError('Invalid temperature scale')
    for key in ('reference_K', 'offset_K'):
        positive(transform[key], key)
    if np.isinf(temperature).any():
        raise ValueError('Infinite source temperature')
    return transform['offset_K'] + transform['scale'] * (temperature - transform['reference_K'])


def export_fields(report, cp_run, hx_run, destination):
    import numpy as np
    if report['state'] != 'coupled':
        raise ValueError('Cannot export fields for an unsupported system')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    records = {}
    for label, folder in [('cold_plate', Path(cp_run)), ('exchanger', Path(hx_run))]:
        source = folder / 'temperature.npz'
        transform = report['field_transforms'][label]
        with np.load(source) as z:
            old = z['temperature_K']
            defined = z['temperature_defined']
            if not np.array_equal(np.isfinite(old), defined) or old.shape[0] != 3:
                raise ValueError('Invalid source temperature mask')
            new = transform_field(old, transform)
        target = destination / (label + '_temperature.npz')
        np.savez_compressed(target, temperature_K=new, temperature_defined=defined)
        records[label] = dict(source_temperature_sha256=digest(source), output_sha256=digest(target),
            geometry_sha256=digest(folder / 'geometry.npz'), geometry_source=str(folder / 'geometry.npz'),
            flow_source=json.loads((folder/'result.json').read_text()).get('flow_source',str(folder)) if (folder/'result.json').exists() else str(folder), transform=transform,
            temperature_min_K=float(np.nanmin(new)), temperature_max_K=float(np.nanmax(new)),
            scope='Frozen-flow affine reuse, not time evolution; cold plate is one identical branch; original phase order retained')
        maximum=float(np.nanmax(new))
        stack_source=folder/'stack_temperature.npz'
        if label=='cold_plate' and stack_source.exists():
            with np.load(stack_source) as z:
                stack={key:transform_field(z[key],transform) if key.endswith('_K') else z[key].copy() for key in z.files}
            stack_file=destination/'stack_temperature.npz';np.savez_compressed(stack_file,**stack)
            stack_max=max(float(np.nanmax(value)) for key,value in stack.items() if key.endswith('_K'))
            maximum=max(maximum,stack_max)
            records['solid_stack']=dict(source_temperature_sha256=digest(stack_source),output_sha256=digest(stack_file),
                temperature_max_K=stack_max,transform=transform,scope='Explicit material-layer temperatures; coordinates preserved; ideal contacts')
        if label=='cold_plate' and abs(maximum-report['maximum_component_temperature_K'])>1e-7:
            raise ValueError('Reconstructed all-material peak differs from coupled result')
    (destination / 'fields.json').write_text(json.dumps(records, indent=2))
    return records
