"""Verify identical native RANS continuation and rejection of a mismatched case."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
os.environ.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE',OMP_STACKSIZE='32M',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lica_thermal.runner import atomic_json


def main():
    import psutil
    proc=psutil.Process();proc.cpu_affinity(proc.cpu_affinity()[:2])
    if os.name=='nt':proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-run',type=Path,required=True);p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--initial-from',type=Path,help='Compatible perturbed initial field instead of a converged seed');a=p.parse_args()
    native=a.native_run.resolve();source=sorted(native.glob('half_ny*'),key=lambda x:int(x.name.split('ny')[1]))[0]
    exe=native/'build/native_rans_channel.exe';output=a.output.resolve();output.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['PATH']=str(Path(a.compiler).parent)+os.pathsep+env.get('PATH','')
    original=(source/'benchmark.in').read_text().splitlines();parameters=original[0].split()
    case=json.loads((source/'case.json').read_text());initial_source=a.initial_from.resolve() if a.initial_from else source
    if (initial_source/'grid.dat').read_bytes()!=(source/'grid.dat').read_bytes():raise ValueError('Initial field mesh differs')
    initial_case=json.loads((initial_source/'case.json').read_text())
    for key in ('model','nu_m2_s','rho_kg_m3','acceleration_m_s2','flow_boundaries'):
        if initial_case[key]!=case[key]:raise ValueError(f'Initial field physics differs: {key}')
    if 'perturbed' not in initial_case['initialization']:raise ValueError('Restart test requires a perturbed transient initial field')
    case['initialization']=initial_case['initialization'];case.pop('seed_profile',None)
    case['initial_field_sha256']=hashlib.sha256((initial_source/'initial.dat').read_bytes()).hexdigest()
    signature=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
    def setup(name):
        folder=output/name;folder.mkdir()
        (folder/'grid.dat').write_bytes((source/'grid.dat').read_bytes())
        (folder/'initial.dat').write_bytes((initial_source/'initial.dat').read_bytes());atomic_json(folder/'case.json',case)
        return folder
    def execute(folder,steps,tag,identity=signature):
        args=parameters.copy();args[1]=str(steps);(folder/'benchmark.in').write_text(' '.join(args)+'\n'+identity+'\n')
        with (folder/(tag+'.log')).open('w') as log:
            return subprocess.run([str(exe)],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
    continuous=setup('continuous');split=setup('split');mismatch=setup('mismatch')
    if execute(continuous,240,'continuous') or execute(split,120,'first') or execute(split,240,'resumed'):
        raise RuntimeError('Restart verification execution failed')
    aa=np.loadtxt(continuous/'rans_profile.csv',skiprows=1,delimiter=',');bb=np.loadtxt(split/'rans_profile.csv',skiprows=1,delimiter=',')
    error=float(abs(aa-bb).max());binary_equal=(continuous/'rans_checkpoint.bin').read_bytes()==(split/'rans_checkpoint.bin').read_bytes()
    (mismatch/'rans_checkpoint.bin').write_bytes((split/'rans_checkpoint.bin').read_bytes())
    rejection=execute(mismatch,260,'mismatch','0'*64)
    explicit_rejection='RANS restart configuration mismatch' in (mismatch/'mismatch.log').read_text()
    report={'passed':error==0 and binary_equal and rejection!=0 and explicit_rejection,
            'maximum_profile_difference':error,'checkpoint_binary_identical':binary_equal,'mismatched_case_rejected':explicit_rejection and rejection!=0,
            'executable_sha256':hashlib.sha256(exe.read_bytes()).hexdigest(),
            'scope':'240 native momentum/pressure/k/omega steps vs 120+120 from checkpoint, same executable/grid/configuration. Cross-version migration and interrupted-write recovery are not established.'}
    atomic_json(output/'result.json',report);atomic_json(ROOT/'verification/native_rans_restart.json',report);print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
