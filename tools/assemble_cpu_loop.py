"""Connect accepted independent CFD results; no extrapolated flow response."""
from pathlib import Path
import sys,json,argparse,hashlib,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.cooling_loop import FrozenHXPoint,solve_fixed_flow


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    campaign=a.root.resolve();report={'stage':'waiting_for_CFD_components','components':{},'systems':[]}
    loaded={}
    for tag in ('CP05','CP10','CP20','HX10','HX20','HX40'):
        run=campaign/tag/'runs/result';path=run/'result.json'
        if path.exists():
            raw=path.read_bytes();d=json.loads(raw)
            if d.get('passed') is True and d.get('state')=='complete':
                if d['relative_heat_balance']>1e-7:raise ValueError('Accepted source has invalid energy balance')
                loaded[tag]=(run,d);report['components'][tag]={'state':'accepted','sha256':hashlib.sha256(raw).hexdigest()}
                continue
        status=run/'status.json';terminal=campaign/tag/'terminal.json'
        info=json.loads(terminal.read_text()) if terminal.exists() else (json.loads(status.read_text()) if status.exists() else {'state':'queued'})
        report['components'][tag]={'state':info.get('state','unknown')}
    setups=[('one_cpu_low_flow',1,'CP10','HX10'),('one_cpu',1,'CP20','HX20'),
            ('two_cpu_parallel',2,'CP10','HX20'),('four_cpu_parallel',4,'CP05','HX20'),
            ('four_cpu_higher_flow',4,'CP10','HX40')]
    for name,n,cp_tag,hx_tag in setups:
        if cp_tag not in loaded or hx_tag not in loaded:continue
        cp_run,cp=loaded[cp_tag];hx_run,hx=loaded[hx_tag]
        point=FrozenHXPoint.from_gyroid(hx_run/'result.json',4180.)
        cp_flow=cp['streams']['water']['prescribed_port_net_kg_s']
        if abs(n*cp_flow/point.hot_mass_kg_s-1)>1e-8:raise ValueError('Parallel branch flows do not match total HX flow')
        entry={'name':name,'parallel_cold_plates':n,'total_heat_W':200.,'per_plate_heat_W':200./n,
               'cp_source':cp_tag,'hx_source':hx_tag,'flow_assumption':'Symmetric equal branches, prescribed total flow; manifold distribution not yet computed'}
        try:
            loop=solve_fixed_flow(point,cpu_heat_W=200.,facility_inlet_K=303.15,
                                  it_mass_kg_s=point.hot_mass_kg_s,facility_mass_kg_s=point.cold_mass_kg_s)
            peak=loop['temperature']['cold_plate_inlet_K']+cp['heater_to_inlet_resistance_K_W']*200./n
            dp_it=cp['pressure']['water']['total_pressure_drop_Pa']+hx['pressure']['hot']['total_pressure_drop_Pa']
            dp_f=hx['pressure']['cold']['total_pressure_drop_Pa']
            entry.update(state='component_coupled',loop=loop,heater_footprint_peak_K=peak,
                         pressure_loss_components_it_Pa=dp_it,pressure_loss_hx_facility_Pa=dp_f,
                         ideal_hydraulic_power_components_W=(point.hot_mass_kg_s*dp_it+point.cold_mass_kg_s*dp_f)/995.7,
                         temperature_method='Exact linear reuse of the constant-property cold-plate energy response at identical flow; not a fitted h or new CPU junction model',
                         pressure_scope='Internal pressure stations; no manifold, external piping, fittings or pump efficiency',
                         single_phase_temperature_screen_pass=peak<368.15)
        except ValueError as exc:entry.update(state='outside_component_support',reason=str(exc))
        report['systems'].append(entry)
    if len(loaded)==6:report['stage']='initial_component_campaign_complete'
    elif loaded:report['stage']='partial_component_results'
    out=campaign/'analysis';out.mkdir(exist_ok=True)
    temporary=out/('system_summary.%s.tmp'%os.getpid());temporary.write_text(json.dumps(report,indent=2));temporary.replace(out/'system_summary.json')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
