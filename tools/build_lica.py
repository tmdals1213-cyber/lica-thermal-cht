"""Create an isolated, provenance-recorded LICA build with optional thermal hooks.

Never writes to the source package or launches its flow solver.
"""
from pathlib import Path
import argparse,hashlib,json,os,re,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1]
NAMES=['mod_common','mod_flowarray','mod_stl_sdf','mod_rotor_motion',
       'mod_ibm_surface_velocity','mod_ibm_coupled_targets','mod_ibm_pressure_neumann',
       'mod_movingIBM','mod_poiss_mgbicg','lica_sgs','lica_movingIBM','lica_sphere',
       'poiss_mgbicgstab','ambient_boundaries','thermal_core','lica_thermal_bridge','lica']
FLAGS=['-std=legacy','-fopenmp','-fdefault-integer-8','-fdefault-real-8','-fdefault-double-8','-ffree-line-length-none','-O2']


def patch_main(source):
    boundary=re.search(r'(?m)^ *SUBROUTINE READINPUTFILE\b',source)
    if boundary is None: raise ValueError('Cannot identify LICA main program boundary')
    main,rest=source[:boundary.start()],source[boundary.start():]
    substitutions={
      '      USE MOD_IBM_PRESSURE_NEUMANN':'      USE MOD_IBM_PRESSURE_NEUMANN\n      USE LICA_THERMAL_BRIDGE',
      '      CALL POISINIT                          ! POISSON COEFFICIENTS':'      CALL POISINIT                          ! POISSON COEFFICIENTS\n      CALL LICA_THERMAL_INITIALIZE()',
      '        TIME=TIME+DT':'        CALL LICA_THERMAL_ADVANCE(DT)\n        TIME=TIME+DT',
      '      CALL DEALLO_ARRAY                  ! DEALLOCATE FLOW ARRAY':'      CALL LICA_THERMAL_FINALIZE()\n      CALL DEALLO_ARRAY                  ! DEALLOCATE FLOW ARRAY'}
    for old,new in substitutions.items():
        if main.count(old)!=1: raise ValueError(f"LICA source interface changed: {old}")
        main=main.replace(old,new,1)
    # Add thermal snapshots only beside WRITEFIELD calls in MAIN.
    main=main.replace('CALL WRITEFIELD', 'CALL LICA_THERMAL_OUTPUT()\n          CALL WRITEFIELD')
    return main+rest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Selected LICA case package containing src/')
    p.add_argument('--compiler',required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();compiler=shutil.which(args.compiler)
    if not compiler:raise SystemExit('Fortran compiler not found')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    env.update(OMP_NUM_THREADS='1',OMP_DYNAMIC='FALSE')
    original={};patched={};commands=[]
    with (output/'build.log').open('w',encoding='utf-8') as log:
        for name in NAMES:
            source=(ROOT/'src' if name in ('thermal_core','lica_thermal_bridge') else args.source/'src')/(name+'.f90')
            data=source.read_bytes();original[name]=hashlib.sha256(data).hexdigest()
            if name=='lica':data=patch_main(data.decode('utf-8').replace('\r\n','\n')).encode('utf-8')
            (output/(name+'.f90')).write_bytes(data);patched[name]=hashlib.sha256(data).hexdigest()
            command=[compiler,*FLAGS,*(['-fmax-stack-var-size=1048576'] if name in ['lica','lica_sgs','poiss_mgbicgstab'] else ['-frecursive']),'-c',name+'.f90','-o',name+'.o']
            commands.append(command);subprocess.run(command,cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        executable=output/('lica_thermal.exe' if os.name=='nt' else 'lica_thermal')
        command=[compiler,'-fopenmp']+(['-Wl,--stack,268435456'] if os.name=='nt' else [])+[name+'.o' for name in NAMES]+['-o',str(executable)]
        subprocess.run(command,cwd=output,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        commands.append(command)
    record={'status':'compiled','source_package':str(args.source.resolve()),'original_sha256':original,
            'build_source_sha256':patched,'commands':commands,'solver_launched':False,
            'limitations':['Existing flow boundary and geometry code remain case-specific','Stationary, laminar, constant-property thermal coupling only','Thermal interfaces are whole-cell Cartesian approximations']}
    (output/'build.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({'status':'compiled','executable':str(executable),'solver_launched':False}))

if __name__=='__main__':main()
