"""Expose original moving-IBM time steps without changing their numerical path.

Copies a provenance-verified isolated fan build. The native program's own
initialization, RK substeps and finalization become callable C entry points.
No temperature or variable-density support is claimed by this interface alone.
"""
from pathlib import Path
import argparse,json,re,os,sys,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json
from build_native_solid import replace_once
from build_lica import FLAGS


def transform(source):
    prefix,rest=re.split(r'(?m)^       SUBROUTINE READINPUTFILE',source,maxsplit=1)
    header,body=prefix.split('      CALL TIMESTAMP ( )',1)
    header=replace_once(header,'      PROGRAM MAIN','      MODULE FAN_LIVE_API\n      USE ISO_C_BINDING, ONLY:C_DOUBLE,C_INT')
    header+='      INTEGER*8 :: API_ONCE\n      LOGICAL :: API_READY=.FALSE.\n      CONTAINS\n'
    init,tail=body.split('      DO 2000 M=1,NTST',1)
    step,finish=tail.split(' 2000 CONTINUE',1)
    # Final PROGRAM END is followed only by separator comments before READINPUT.
    finish=re.sub(r'(?m)^      STOP\s*$','',finish)
    finish=re.sub(r'(?m)^      END\s*$', '      API_READY=.FALSE.\n      END SUBROUTINE',finish,count=1)
    interfaces='''
      SUBROUTINE FAN_API_FIELDS(UX,UY,UZ,PRESS,T_SECONDS,ANGLE_RADIANS) BIND(C)
      REAL(C_DOUBLE),INTENT(OUT)::UX(N1,N2M,N3M),UY(N1M,N2,N3M),UZ(N1M,N2M,N3),PRESS(N1M,N2M,N3M)
      REAL(C_DOUBLE),INTENT(OUT)::T_SECONDS,ANGLE_RADIANS
      IF(.NOT.API_READY)ERROR STOP 'Live fan is not initialized'
      UX=U(1:N1,1:N2M,1:N3M)*REFERENCE_SPEED
      UY=V(1:N1M,1:N2,1:N3M)*REFERENCE_SPEED
      UZ=W(1:N1M,1:N2M,1:N3)*REFERENCE_SPEED
      PRESS=P(1:N1M,1:N2M,1:N3M)*RHO*REFERENCE_SPEED**2
      T_SECONDS=TIME*REFERENCE_TIME;ANGLE_RADIANS=ANGLE_NOW
      END SUBROUTINE
      END MODULE
'''
    return header+'''      SUBROUTINE FAN_API_INITIALIZE() BIND(C)
      IF(API_READY)ERROR STOP 'One live native fan per process'
      CALL TIMESTAMP ( )'''+init+'''
      M=0;API_READY=.TRUE.
      END SUBROUTINE
      SUBROUTINE FAN_API_ADVANCE(DT_LIMIT,T_SECONDS,ACTUAL_DT) BIND(C)
      REAL(C_DOUBLE),VALUE::DT_LIMIT
      REAL(C_DOUBLE),INTENT(OUT)::T_SECONDS,ACTUAL_DT
      REAL(C_DOUBLE)::OLD_TIME
      IF(.NOT.API_READY.OR.DT_LIMIT<=0)ERROR STOP 'Invalid live fan advance'
      OLD_TIME=TIME;DTT=MIN(DTT,DT_LIMIT/REFERENCE_TIME);DT=MIN(DT,DTT)
      M=M+1
      DO 2000 API_ONCE=1,1
'''+step+''' 2000 CONTINUE
      T_SECONDS=TIME*REFERENCE_TIME;ACTUAL_DT=(TIME-OLD_TIME)*REFERENCE_TIME
      END SUBROUTINE
      SUBROUTINE FAN_API_CLOSE() BIND(C)
      IF(.NOT.API_READY)RETURN
'''+finish+interfaces+'       SUBROUTINE READINPUTFILE'+rest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source=a.from_build.resolve();meta=json.loads((source/'provenance.json').read_text(encoding='utf-8'))
    for name,digest in meta['compiled_source_sha256'].items():
        if sha(source/(name+'.f90'))!=digest:raise ValueError('Archived fan source hash differs: '+name)
    cfg=json.loads((ROOT/'private/local_environment.json').read_text());compiler=cfg['compiler'];out=a.output.resolve();shutil.copytree(source,out)
    original=(out/'lica.f90').read_text(encoding='utf-8');(out/'fan_live_api.f90').write_text(transform(original),encoding='utf-8')
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','')
    names=list(meta['compiled_source_sha256']);names.remove('lica');names.append('fan_live_api')
    commands=[[compiler,*FLAGS,'-fmax-stack-var-size=4096','-fcheck=bounds','-c','fan_live_api.f90','-o','fan_live_api.o'],
              [compiler,'-fopenmp','-shared',*[n+'.o' for n in names],'-o','fan_live.dll']]
    with (out/'live_build.log').open('w',encoding='utf-8') as log:
        for cmd in commands:subprocess.run(cmd,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    atomic_json(out/'live_provenance.json',dict(base_fan_build=str(source),grid_cells=meta['grid_cells'],commands=commands,
        api_source_sha256=sha(out/'fan_live_api.f90'),generator_sha256=sha(Path(__file__)),dll_sha256=sha(out/'fan_live.dll'),
        native_numerics='Unchanged native RK3 / moving IBM / pressure openings. Externally bounded physical step.',
        thermal_coupled=False,variable_density_coupled=False,moving_SST=False))
    print(out/'fan_live.dll')


if __name__=='__main__':main()
