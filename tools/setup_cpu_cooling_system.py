"""Prepare system interfaces and exercise coupling using accepted small-core data.

The 5 W exercise below is a numerical connection check, NOT a 200 W CPU result.
"""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from lica_thermal.cooling_loop import FrozenHXPoint,solve_fixed_flow


def main():
    out=ROOT/'concepts/cpu_cooling_system_20261217'; out.mkdir(exist_ok=True)
    source=ROOT/'film/datacenter_gyroid_results_20261217/sources'
    records={}; checks=[]
    def check(name,ok):
        if not ok: raise AssertionError(name)
        checks.append({'test':name,'passed':True})
    def rejected(fn):
        try: fn()
        except ValueError: return True
        return False
    for name in ('R_MB72','R_MS72'):
        hx=FrozenHXPoint.from_gyroid(source/name/'result.json',4180.)
        kw=dict(cpu_heat_W=5.,facility_inlet_K=281.95,it_mass_kg_s=hx.hot_mass_kg_s,
                facility_mass_kg_s=hx.cold_mass_kg_s)
        r=solve_fixed_flow(hx,**kw); records[name]=r
        zero=solve_fixed_flow(hx,**dict(kw,cpu_heat_W=0.))
        check(name+'_zero_load_equilibrium',all(abs(t-281.95)<1e-10 for t in zero['temperature'].values()))
        pump=solve_fixed_flow(hx,**kw,pump_heat_to_it_W=.2)
        check(name+'_pump_heat_accounting',abs(pump['heat_rejected_W']-5.2)<1e-12)
        check(name+'_no_cpu_temperature_invented',r['cpu_peak_temperature_K'] is None)
        check(name+'_reject_flow_rescaling',rejected(lambda:solve_fixed_flow(hx,**dict(kw,it_mass_kg_s=2*hx.hot_mass_kg_s))))
        check(name+'_reject_200W_old_core',rejected(lambda:solve_fixed_flow(hx,**dict(kw,cpu_heat_W=200.))))
        check(name+'_reject_wrong_cp',rejected(lambda:FrozenHXPoint.from_gyroid(source/name/'result.json',4000.)))
    check('fixed_load_rejects_same_heat',records['R_MB72']['heat_rejected_W']==records['R_MS72']['heat_rejected_W']==5.)
    check('stronger_core_lowers_coolant_temperature',records['R_MS72']['temperature']['cold_plate_inlet_K']<records['R_MB72']['temperature']['cold_plate_inlet_K'])
    # Unequal capacity rates catch accidental use of one flow on both circuits.
    unequal=FrozenHXPoint(.01,.02,4180.,20.,(280.,350.),{'kind':'algebra_fixture_only'})
    u=solve_fixed_flow(unequal,cpu_heat_W=100.,facility_inlet_K=300.,it_mass_kg_s=.01,facility_mass_kg_s=.02)
    check('unequal_flow_heat_balance',abs((u['temperature']['cold_plate_outlet_K']-u['temperature']['cold_plate_inlet_K'])/(u['temperature']['facility_outlet_K']-300.)-2)<1e-10)
    report={'passed':True,'scope':'Coupling implementation checks using prior small-core CFD, not new CPU/product performance',
            'checks':checks,'records':records}
    (out/'coupling_check.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    plan={'stage':'component_CFD_implemented_execution_tracked_separately','task':'CPU cold plate + Gyroid CDU + prescribed facility-water sink',
          'design_assumptions_not_product_specs':{'total_system_heat_W':200.,'cold_plate_reference_heater_W':50.,'parallel_plate_counts':[1,2,4],
            'facility_inlet_C':30.,'fixed_flow_start_L_min':{'IT':.2,'facility':.2},
            'cold_plate_flow_sweep_L_min':[.05,.1,.2],'exchanger_flow_sweep_L_min':[.1,.2,.4],
            'cpu_heated_footprint_mm':[20.,20.],'cold_plate_envelope_mm':[40.,40.,8.],
            'cold_plate_candidate':'Copper base with parallel water channels, explicit inlet/outlet plenums',
            'chip_package':'First prescribe heater-footprint heat flux; package/TIM stack required before junction-temperature claims'},
          'external_surfaces':'Adiabatic initially; no external natural convection solve',
          'cold_plate_component':{'state':'native_3D_flow_and_CHT_implemented_smoke_passed_steady_pending','export':['port_mixed_temperature','pressure_loss','base_peak_temperature','source_identity','flow_range','property_model']},
          'hx_component':{'state':'native_four_port_body_CFD_implemented_smoke_passed_steady_pending','geometry':'../product_v1_20261217/parameters.json','export':['both_outlet_temperatures','both_pressure_losses','heat_rate','mass_energy_balance','source_identity','flow_range']},
          'coupler':{'state':'fixed_flow_energy_closure_implemented','flow_mode_now':'prescribed','next':'pump curve intersection with cold plate + HX + pipes losses'},
          'comparison':['same_CPU_load_and_flow: temperatures and required pump head',
                        'same_pump: operating flow and CPU/base temperature',
                        'same_temperature_limit: maximum sustainable CPU heat'],
          'no_extrapolation':'Old 16x8x8 mm core result is used only for the separate 5 W connection check; not for this design target',
          'system_geometry_render':'Layout only; line colors indicate circuit role, not computed temperature',
          'execution_receipt':'private/cpu_system_20261217/deployment.json',
          'mesh_mm':.5,'maximum_simultaneous_nodes':6,'OpenMP_threads_per_node':16,
          'physics':'Laminar constant-property water; adiabatic exterior; no TIM or chip junction stack; first grid pending refinement'}
    (out/'system_plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({'output':str(out),'checks_passed':len(checks),
                      'coolant_check_C':{k:v['temperature']['cold_plate_inlet_K']-273.15 for k,v in records.items()}},indent=2))


if __name__=='__main__':main()
