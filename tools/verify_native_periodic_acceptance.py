"""Audit compatible evidence for the native periodic-channel gate only."""
from pathlib import Path
import argparse,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.runner import atomic_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-run',type=Path,required=True)
    p.add_argument('--restart-run',type=Path,required=True)
    p.add_argument('--timestep-run',type=Path,required=True)
    a=p.parse_args();native=a.native_run.resolve()
    read=lambda path:json.loads(path.read_text())
    run=read(native/'status.json');refinement=read(ROOT/'verification/native_rans_refinement.json')
    restart=read(a.restart_run/'result.json');time=read(a.timestep_run/'status.json')
    digest=hashlib.sha256((native/'build/native_rans_channel.exe').read_bytes()).hexdigest()
    rows=run.get('cases',[])
    checks={
        'native_run_complete':run.get('state')=='complete' and run.get('passed') is True,
        'all_stationary_equations_and_shear_balances':len(rows)>=3 and all(r.get('stationary_balance_audit',{}).get('passed') for r in rows),
        'spatial_refinement':refinement.get('passed') is True and refinement.get('all_stationary_balance_audits_passed') is True,
        'same_refinement_case_folders':bool(rows) and {Path(r['case_folder']).resolve() for r in refinement['cases']}=={native/f"half_ny{r['half_channel_cells']}" for r in rows},
        'restart_same_executable':restart.get('passed') is True and restart.get('executable_sha256')==digest,
        'transient_timestep_same_executable':time.get('state')=='complete' and time.get('passed') is True and time.get('executable_sha256')==digest,
    }
    report={'passed':all(checks.values()),'checks':checks,'native_run':str(native),
        'restart_run':str(a.restart_run.resolve()),'timestep_run':str(a.timestep_run.resolve()),'executable_sha256':digest,
        'fine_pair_bulk_relative_change':refinement['fine_pair_bulk_relative_change'],
        'fine_pair_Cf_relative_change':refinement['fine_pair_Cf_relative_change'],
        'scope':'Native SST-2003m fully-developed periodic plane channel: grid, transient timestep, stationary equation/force balance and same-build restart verification.',
        'remaining':['Inlet/outlet pressure and RANS transport','General 3D/immersed geometry','EARSM','Native turbulent heat transfer','Sharp-interface CHT']}
    atomic_json(ROOT/'verification/native_rans_periodic.json',report);print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
