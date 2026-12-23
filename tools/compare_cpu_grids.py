"""Compare only accepted, physically matched layered cold-plate runs."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.cpu_system_analysis import read_accepted,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    report={'scope':'One two-grid sensitivity comparison, not mesh-independent accuracy'}
    try:
        files=[a.root/v/'runs/result/result.json' for v in ('RCP10','RCP10F')]
        d=[read_accepted(f,'cold_plate') for f in files]
        for key in ('component','flow_L_min','heater_W','cold_plate_layout','inlet_profile','advection','projection_metric','layered_package'):
            if d[0]['input'][key]!=d[1]['input'][key]:raise ValueError('Grid pair physics differ: '+key)
        report.update(state='complete',sources=[{'path':str(f),'sha256':digest(f)} for f in files],spacing_mm=[v['input']['h_mm'] for v in d],metrics={})
        for name,values in [('R_hotspot_to_inlet_K_W',[v['heater_to_inlet_resistance_K_W'] for v in d]),
                            ('internal_pressure_drop_Pa',[v['pressure']['water']['total_pressure_drop_Pa'] for v in d])]:
            report['metrics'][name]={'coarse':values[0],'fine':values[1],'relative_change':values[1]/values[0]-1}
    except (OSError,KeyError,ValueError) as e:report.update(state='blocked_by_component',reason=str(e))
    out=a.root/'analysis';out.mkdir(exist_ok=True);(out/'grid_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
