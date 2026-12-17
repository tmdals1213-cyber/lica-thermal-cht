"""Physical rho*u predictor and EOS-pressure coupling in the actual native rotor.

Reuses original LICA convection/stress, moving IBM target interpolation and IBM
continuity source. First-order explicit momentum replaces RK/ADI in THIS isolated
build. The shared native pressure kernel projects density-storage mass flux,
with pressure/IBM iterations after the EOS update.
Thermal density is restricted to a fixed downstream region; rotor remains cold.
"""
from pathlib import Path
import argparse,json,re,os,sys,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from build_live_fan import transform
from build_native_solid import replace_once,routine_patch
from density_momentum_hooks import momentum
from build_lica import FLAGS
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


def density_source(text):
    text=routine_patch(text,'RHS',momentum)
    def div(s):
        s=replace_once(s,'      USE MOD_COMMON','      USE MOD_COMMON\n      USE LICA_LOWMACH_STATE,ONLY:LM_FACE')
        for c,v in enumerate('UVW',1):s=re.sub(r'\b'+v+r'\(([^()]+)\)',lambda m:m[0]+f'*LM_FACE({c},{m[1]})',s)
        for c in range(1,4):s=s.replace(f'EXTENSION_VELOCITY(N,{c})',f'EXTENSION_VELOCITY(N,{c})*LM_FACE({c},II,JJ,KK)')
        return s
    text=routine_patch(text,'DIVGS',div)
    def project(s):
        s=replace_once(s,'       USE MOD_COMMON','       USE MOD_COMMON\n       USE LICA_LOWMACH_STATE,ONLY:LM_FACE')
        for c,axis in enumerate('XYZ',1):s=s.replace(f'*VVD{axis}('+['I','J','K'][c-1]+')',f'*VVD{axis}('+['I','J','K'][c-1]+f')/LM_FACE({c},I,J,K)')
        return s
    text=routine_patch(text,'UCALC',project)
    def explicit(_):return '''
      SUBROUTINE RHSNLHS
      USE MOD_COMMON
      USE MOD_FLOWARRAY,ONLY:U,V,W,RHS1,RK3XO,RK3YO,RK3ZO,RK3XOO,RK3YOO,RK3ZOO
      USE LICA_LOWMACH_STATE,ONLY:FAN_DENSITY_SAVE_FREE
      IMPLICIT NONE
      IF(ILES/=0)ERROR STOP 'Moving SST is not enabled in this density commissioning build'
      ! This first-order branch has no old RK stages or SGS RHS input. Explicitly
      ! initialize scratch: multiplying uninitialized NaN by RO=0 or ILES=0
      ! still produces NaN and makes results depend on heap allocation history.
      RHS1=0;RK3XO=0;RK3YO=0;RK3ZO=0;RK3XOO=0;RK3YOO=0;RK3ZOO=0
      CALL RHS
      CALL FAN_DENSITY_SAVE_FREE()
      CALL RHS_IBM
      U(2:N1M,1:N2M,1:N3M)=U(2:N1M,1:N2M,1:N3M)+RHS1(2:N1M,1:N2M,1:N3M,1)
      V(1:N1M,2:N2M,1:N3M)=V(1:N1M,2:N2M,1:N3M)+RHS1(1:N1M,2:N2M,1:N3M,2)
      W(1:N1M,1:N2M,2:N3M)=W(1:N1M,1:N2M,2:N3M)+RHS1(1:N1M,1:N2M,2:N3M,3)
      CALL AMBIENT_PREDICT
      END
'''
    return routine_patch(text,'RHSNLHS',explicit)


def boundary_source(text):
    pattern=r'(?im)^subroutine ambient_predict\s*$[\s\S]*?^end subroutine\s*$'
    predictor='''subroutine ambient_predict
 use mod_common
 use mod_flowarray,only:U,V,W
 use lica_lowmach_state,only:lm_rx
 implicit none
 integer::j,k
 real*8::left_pb,right_pb
 do k=1,N3M
  do j=1,N2M
   ! Lagged reservoir total pressure; entering gas has reference density.
   left_pb=-.5d0*max(U(1,j,k),0d0)**2
   right_pb=-.5d0*min(U(N1,j,k),0d0)**2
   U(1,j,k)=(lm_rx(2,j,k)*U(2,j,k)+DTCONST*2d0*left_pb/SDX(1))/lm_rx(1,j,k)
   U(N1,j,k)=(lm_rx(N1M,j,k)*U(N1M,j,k)-DTCONST*2d0*right_pb/SDX(N1M))/lm_rx(N1,j,k)
  enddo
 enddo
 call ambient_blocked_normals
end subroutine
'''
    text,n=re.subn(pattern,predictor,text)
    if n!=1:raise ValueError('Expected one pressure-opening predictor')
    start=text.index('subroutine ambient_project(phi)');end=text.index('end subroutine',start)+len('end subroutine');part=text[start:end]
    part=replace_once(part,' use mod_common',' use mod_common\n use lica_lowmach_state,only:lm_rx')
    part=part.replace('/SDX(1)','/SDX(1)/lm_rx(1,1:N2M,1:N3M)').replace('/SDX(N1M)','/SDX(N1M)/lm_rx(N1,1:N2M,1:N3M)')
    return text[:start]+part+text[end:]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    base=a.from_build.resolve();meta=json.loads((base/'provenance.json').read_text(encoding='utf-8'))
    for n,d in meta['compiled_source_sha256'].items():
        if sha(base/(n+'.f90'))!=d:raise ValueError('Changed archived native source: '+n)
    out=a.output.resolve();shutil.copytree(base,out);cfg=json.loads((ROOT/'private/local_environment.json').read_text());compiler=cfg['compiler']
    text=transform((out/'lica.f90').read_text(encoding='utf-8'));text=density_source(text)
    text=replace_once(text,'      MODULE FAN_LIVE_API','      MODULE FAN_LIVE_API\n      USE LICA_LOWMACH_STATE')
    text=replace_once(text,'      CALL FAN_OBSERVE_INITIALIZE()','      CALL FAN_OBSERVE_INITIALIZE()\n      CALL FAN_DENSITY_INITIALIZE(RHO)\n      GAMMA=0;RO=0;GAMMA(1)=1')
    text=replace_once(text,'      M=M+1','      CALL FAN_DENSITY_BEGIN()\n      M=M+1')
    text=replace_once(text,'      OLD_TIME=TIME;DTT=MIN(DTT,DT_LIMIT/REFERENCE_TIME);DT=MIN(DT,DTT)',
        '''      OLD_TIME=TIME
      DTT=MIN(DTT,DT_LIMIT/REFERENCE_TIME,2d-5/REFERENCE_TIME, &
        .5d0*REI/MAXVAL(LM_RHO)/MAX(MAXVAL(ABS(U))**2+MAXVAL(ABS(V))**2+MAXVAL(ABS(W))**2,1d-30), &
        .2d0*MINVAL(LM_RHO)/(REI*(MAXVAL(SSDX(1:N1M))**2+MAXVAL(SSDY(1:N2M))**2+MAXVAL(SSDZ(1:N3M))**2)))
      DT=MIN(DT,DTT)''')
    text=replace_once(text,'        DO 1000 MSUB= 1,3','        DO 1000 MSUB= 1,1')
    text=replace_once(text,'            CALL PREPARE_PRESSURE_NEUMANN','            CALL FAN_DENSITY_REFRESH()\n            PRESSURE_GRADIENT=0D0')
    for phrase in ['CALL POISSON(RHS1(1,1,1,1),RHS1(1,1,1,2))','CALL UCALC(RHS1(1,1,1,1))','CALL PCALC(RHS1(1,1,1,1),RHS1(1,1,1,2))','CALL PRESSURE_STAGE_AUDIT']:
        text=replace_once(text,phrase,'CONTINUE ! Deferred to the coupled density-pressure solve.')
    # No accepted fields/statistics are written from an unprojected predictor.
    text=replace_once(text,'        CALL FAN_OBSERVE_STEP()','        CALL FAN_DENSITY_SAVE_PREDICTOR()')
    before,after=text.split('      SUBROUTINE FAN_API_CLOSE()',1)
    before=before.replace('CALL WRITEFIELD','CONTINUE ! Snapshot deferred until thermal/EOS commit')
    text=before+'      SUBROUTINE FAN_API_CLOSE()'+after
    commit='''      SUBROUTINE FAN_API_COMMIT() BIND(C)
      CALL FAN_DENSITY_ACCEPT()
      CALL FAN_OBSERVE_STEP()
      IF(MOD(NTIME,NPRINT)==0.OR.NTIME==5)CALL WRITEFIELD
      END SUBROUTINE
      SUBROUTINE FAN_API_CHECKPOINT() BIND(C)
      IF(DENSITY_PENDING)ERROR STOP 'Cannot checkpoint an unaccepted physical step'
      CALL FAN_DENSITY_SAVE_RUNTIME()
      CALL WRITEFIELD
      CALL FAN_OBSERVE_SAVE()
      END SUBROUTINE
'''
    text=replace_once(text,'      SUBROUTINE FAN_API_FIELDS',commit+'      SUBROUTINE FAN_API_FIELDS')
    text=replace_once(text,'      IF(.NOT.API_READY)RETURN',"      IF(.NOT.API_READY)RETURN\n      IF(DENSITY_PENDING)ERROR STOP 'Cannot checkpoint an uncommitted density trial'\n      CALL FAN_DENSITY_SAVE_RUNTIME()")
    (out/'fan_live_density_api.f90').write_text(text,encoding='utf-8')
    (out/'fan_lowmach_state.f90').write_text((ROOT/'src/fan_lowmach_state.f90').read_text(encoding='utf-8'),encoding='utf-8')
    # Reuse the verified density-storage pressure component; no tolerance
    # relaxation or replacement by a prescribed flow field.
    for name in ['thermal_core','pressure_projection']:
        shutil.copy2(ROOT/'build/transient_mass_001'/(name+'.f90'),out/(name+'.f90'))
    (out/'ambient_boundaries.f90').write_text(boundary_source((base/'ambient_boundaries.f90').read_text(encoding='utf-8')),encoding='utf-8')
    env=os.environ.copy();env['PATH']=str(Path(compiler).parent)+os.pathsep+env.get('PATH','');names=list(meta['compiled_source_sha256']);names.remove('lica')
    at=names.index('mod_ibm_pressure_neumann')+1;names[at:at]=['thermal_core','pressure_projection','fan_lowmach_state'];names.append('fan_live_density_api')
    commands=[]
    with (out/'density_build.log').open('w',encoding='utf-8') as log:
        for name in ['thermal_core','pressure_projection','fan_lowmach_state','ambient_boundaries','fan_live_density_api']:
            command=[compiler,*FLAGS,'-fmax-stack-var-size=4096','-fcheck=bounds','-c',name+'.f90','-o',name+'.o'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
        command=[compiler,'-fopenmp','-shared',*[n+'.o' for n in names],'-o','fan_live.dll'];commands.append(command);subprocess.run(command,cwd=out,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    atomic_json(out/'live_provenance.json',dict(base_fan_build=str(base),grid_cells=meta['grid_cells'],commands=commands,dll_sha256=sha(out/'fan_live.dll'),
        compiled_source_sha256={n:sha(out/(n+'.f90')) for n in names},extension_source_sha256={n:sha(ROOT/n) for n in ['tools/build_fan_lowmach.py','tools/density_momentum_hooks.py','tools/build_live_fan.py','src/fan_lowmach_state.f90']},
        native_numerics='Original LICA spatial momentum and moving-IBM targets/mass source; first-order explicit physical rho*u predictor and shared native mass projection with pressure/IBM iteration after EOS update. Fixed downstream thermal region; isothermal rotor.',
        density_API=True,density_diagnostics=10,pressure_mixing_API=True,checkpoint_API=True,thermal_coupled=False,variable_density_coupled='implementation pending execution checks',moving_SST=False))
    print(out/'fan_live.dll')


if __name__=='__main__':main()
