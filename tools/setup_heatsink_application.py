"""Prepare a fixed-power, three-fin steady CHT application without changing solvers."""
from pathlib import Path
import copy, json, os, sys
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_cht_case import prepare
from lica_thermal.runner import atomic_json


def main():
    study = ROOT/'runs/heatsink_application_001'
    study.mkdir(exist_ok=False)
    case = json.loads((ROOT/'cases/cht_cylindrical_pin.json').read_text())
    case['mesh']['cells'] = [24, 14, 16]
    case['materials']['fin'] = case['materials'].pop('pin')
    base = case['geometry']['bodies'][0]
    fins = [dict(name=f'fin_{i+1}', material='fin', geometry=dict(type='box',
                 lower_m=[.032, 0., z], upper_m=[.064, .006, z+.002]))
            for i, z in enumerate([.002, .007, .012])]
    case['geometry']['bodies'] = [base, *fins]
    case['boundaries']['xmin']['flow'].update(velocity_m_s=.2, k_m2_s2=.00015, omega_1_s=50.)
    case['boundaries']['ymin']['thermal'] = dict(type='heat_flux', inward_W_m2=.5/(.096*.016))
    case['solve'].update(dt_s=.00125, max_steps=10000, wall_seconds=1200)
    variants = []
    for label, resistance in [('ideal', 0.), ('contact', .002)]:
        c = copy.deepcopy(case)
        c['name'] = f'0.5 W three-fin forced-air CHT: {label} base-fin contact'
        c['geometry']['contacts'] = [dict(bodies=['base', f['name']], resistance_m2K_W=resistance) for f in fins]
        path = ROOT/f'cases/cht_three_fin_{label}_001.json'
        if path.exists(): raise FileExistsError(path)
        atomic_json(path, c)
        package = study/f'{label}_prepared'
        audit = prepare(path, package)
        variants.append(dict(name=label, resistance_m2K_W=resistance, case=str(path),
                             prepared=str(package), run=str(study/label), preflight=audit))
    plan = dict(name='Fixed-power three-fin heatsink: effect of base-fin contact',
        purpose='Calculate peak base temperature, heat partition, outlet heating and static pressure drop at equal inlet flow and power.',
        input_type='Assumed demonstration conditions, not measured product data',
        power_W=.5, inlet_K=300., inlet_velocity_m_s=.2,
        inlet_volume_L_min=.2*.012*.016*60000, domain_mm=[96,14,16],
        base_mm=[96,2,16], fins=dict(count=3,length_mm=32,height_mm=6,thickness_mm=2),
        solid_conductivity_W_mK=150., mesh=[24,14,16], model='SST-2003m, steady low-Mach ideal gas',
        boundaries='Velocity inlet / convective outlet; no-slip top/base; spanwise periodic repeated unit; insulated top; fixed heat input underneath base.',
        fan_scope='Fan supply represented by prescribed inlet velocity. No rotor or fan operating point solved in this application.',
        geometry_scope='Grid-aligned finite fins, stationary whole-cell geometry. Three fins repeat every 16 mm in z.',
        time_scope='Outer and inner iterations are steady nonlinear/pseudo-time iterations, not physical heating time.',
        comparison='Identical geometry, mesh, materials, turbulence inputs, inlet and power. Only base-fin areal contact resistance changes.',
        success='Both inner flow and outer density/temperature convergence; mass and heat residuals below unchanged runtime thresholds.',
        cpu_limit=2, priority='below_normal', accuracy_validated=False,
        variants=variants)
    atomic_json(study/'plan.json', plan)
    atomic_json(study/'status.json', dict(state='prepared', active_solvers=0, completed=[], next='ideal'))
    print(json.dumps(dict(study=str(study), variants=[dict(name=v['name'],preflight=v['preflight']) for v in variants]), indent=2))


if __name__ == '__main__': main()
