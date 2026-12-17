"""Isolated original moving-IBM LICA build with explicit demonstration geometry."""
from pathlib import Path
import json,subprocess,re,os
from build_lica import FLAGS,NAMES
from build_native_solid import replace_once
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json
from fan_boundary_source import corrected_source
ROOT=Path(__file__).resolve().parents[1]


def build(source,compiler,out,shape):
    out.mkdir(parents=True,exist_ok=False);files={};original={}
    names=[n for n in NAMES if n not in ('thermal_core','lica_thermal_bridge')]
    for name in names:
        p=source/'src'/(name+'.f90');files[name]=p.read_text(encoding='utf-8');original[name]=sha(p)
    s=files['mod_common'];nx,ny,nz=shape;nc=nx*ny*nz
    s=replace_once(s,'M1 = 105,M2 = 97,M3 = 97',f'M1 = {nx+1},M2 = {ny+1},M3 = {nz+1}')
    s=re.sub(r'MBODY0=\s*239616',f'MBODY0= {nc}',s)
    s=re.sub(r'MBODY =\s*1246004',f'MBODY = {2*nc}',s);files['mod_common']=s
    files['mod_rotor_motion']=(ROOT/'src/fan_rotor_motion.f90').read_text(encoding='utf-8')
    # FIND_INOUT classifies index-zero exterior velocity ghosts, but face
    # coordinate arrays begin at one. Use the physical boundary coordinate for
    # those unused exterior normal faces; never read X(0)/Y(0)/Z(0).
    s=files['lica_movingIBM']
    for axis,index in [('X','I'),('Y','J'),('Z','K')]:
        old={'X':'FUNCBODY(X(I),YMP(J),ZMP(K),IS)',
             'Y':'FUNCBODY(XMP(I),Y(J),ZMP(K),IS)',
             'Z':'FUNCBODY(XMP(I),YMP(J),Z(K),IS)'}[axis]
        s=replace_once(s,old,old.replace(f'{axis}({index})',f'{axis}(MAX(1,{index}))'))
    files['lica_movingIBM']=s
    files['ambient_boundaries']=corrected_source(files['ambient_boundaries'])
    files['fan_observer']=(ROOT/'src/fan_observer.f90').read_text(encoding='utf-8');names.insert(names.index('lica'),'fan_observer')
    s=files['lica'];s=replace_once(s,'      PROGRAM MAIN','      PROGRAM MAIN\n      USE FAN_OBSERVER')
    s=replace_once(s,"      CALL LOAD_SDF('body.sdf')","      ! Geometry is supplied by analytic demonstration functions in mod_rotor_motion.")
    s=replace_once(s,'      CALL POISINIT                          ! POISSON COEFFICIENTS',
        '      CALL POISINIT                          ! POISSON COEFFICIENTS\n      CALL FAN_OBSERVE_INITIALIZE()')
    s=replace_once(s,'        TIME=TIME+DT','        TIME=TIME+DT\n        CALL FAN_OBSERVE_STEP()')
    s=replace_once(s,'      CALL DEALLO_ARRAY                  ! DEALLOCATE FLOW ARRAY',
        '      CALL FAN_OBSERVE_FINALIZE()\n      CALL DEALLO_ARRAY                  ! DEALLOCATE FLOW ARRAY')
    files['lica']=s
    # Full tube occupies the lateral domain; only x ends are pressure openings.
    s=files['poiss_mgbicgstab'];s=replace_once(s,'        CALL TRIDCOEF','        OPENX=0D0\n        CALL TRIDCOEF');files['poiss_mgbicgstab']=s
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    env.update(OMP_NUM_THREADS='2',OMP_DYNAMIC='FALSE')
    commands=[]
    with (out/'build.log').open('w',encoding='utf-8') as log:
        for name in names:
            (out/(name+'.f90')).write_text(files[name],encoding='utf-8')
            cmd=[compiler,*FLAGS,*(['-fmax-stack-var-size=1048576'] if name in ['lica','lica_sgs','poiss_mgbicgstab'] else ['-frecursive']),'-fcheck=bounds','-c',name+'.f90','-o',name+'.o']
            subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180);commands.append(cmd)
        exe=out/'lica_fan_cht.exe';cmd=[compiler,'-fopenmp','-Wl,--stack,268435456',*[n+'.o' for n in names],'-o',str(exe)]
        subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180);commands.append(cmd)
    atomic_json(out/'provenance.json',dict(original_source_sha256=original,compiled_source_sha256={n:sha(out/(n+'.f90')) for n in names},commands=commands,
        grid_cells=list(shape),
        extension_source_sha256={n:sha(ROOT/n) for n in ['src/fan_rotor_motion.f90','src/fan_observer.f90','src/fan_pressure_predictor.f90','tools/fan_boundary_source.py','tools/build_fan_cht.py']},
        scope='Original moving IBM, momentum and MG pressure solver; corrected pressure-opening predictor; analytic pitched-blade rotor and fixed heatsink geometry; no prescribed inflow or fan performance curve. Initial constant-density laminar commissioning, SST not yet connected.'))
    return exe
